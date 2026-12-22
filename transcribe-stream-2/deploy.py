#!/usr/bin/env python3
"""Run Fish Audio transcribe-stream-2 on a SageMaker endpoint in your own AWS account.

    python deploy.py plan [--instance-type <type>] [settings]    what an instance takes; deploys nothing
    python deploy.py create --model-package <arn> --role <arn> [--instance-type <type>] [--reservation <arn>] [settings]
    python deploy.py scale --min 1 --max 4 [--add-at <streams>] [--never-scale-in]    instances
    python deploy.py update --model-package <arn> --role <arn>    another version, same settings
    python deploy.py configure [settings]                         the same version, other settings
    python deploy.py back                                         to the version before
    python deploy.py delete

Settings: on the 8-GPU instance types the turn detector is on by default, on GPUs of its own: as many
as serve every stream the model's GPUs take, but never more than run the model, or the number
--turn-detector gives (1 to 4). Each of them serves a set number of streams (--turn-detector-sessions),
and a stream that starts while they serve all they can has no turn detector for its whole session: its
turns end, on the CPU, about a second later, with no eager end of turn, and every turn is the caller's,
a backchannel such as "mm-hm" or a TV in the background too. --no-turn-detector leaves it off: an
instance then takes about twice the streams, all of them so. The one-GPU ml.p5.4xlarge has no room for
it. --word-timestamps takes one more GPU, on an 8-GPU instance type. Every other GPU runs the model,
and an instance takes what they take together. What a GPU takes by default (--sessions-per-gpu) is one
figure for every use, under the lowest case measured: what a GPU carries depends on the turn detector,
drafts and how much of the time speakers talk (fewer when they talk more). Load-test traffic like your
clients' to find what an instance serves well for your use (README, Capacity), and add instances
before it with scale --add-at, or set --sessions-per-gpu from it. The turn detector's
(--turn-detector-sessions) is what its GPU's memory holds: a higher number serves no more.
configure takes the whole set, as create does: a setting left out goes back to its default. A model
package from an AWS Marketplace subscription takes no settings for now: it runs the defaults
(transcribe-stream-2-20261222c and later), so plan instances on them.

What an instance takes at the defaults, as plan prints it:

    python deploy.py plan                                ml.p5en.48xlarge, 8 H200: 540, all with the turn detector (4 GPUs)
    python deploy.py plan --turn-detector 3              675, 600 with the turn detector
    python deploy.py plan --word-timestamps              540, all with the turn detector (3 GPUs)
    python deploy.py plan --no-turn-detector             1080
    python deploy.py plan --instance-type ml.p5.48xlarge                   8 H100: 300, all
    python deploy.py plan --instance-type ml.p6-b300.48xlarge              8 B300: 1200, all
    python deploy.py plan --instance-type ml.p5.48xlarge --word-timestamps
                                                         300, 270 with the turn detector (3 GPUs)
    python deploy.py plan --instance-type ml.p5.4xlarge                    1 H100: 75, no turn detector

The model package ARN comes from your AWS Marketplace subscription and names a version in one
region. The role is one SageMaker can assume, with the AmazonSageMakerFullAccess policy.

With --reservation, the ARN of a SageMaker training plan for endpoints, the endpoint runs on the plan's
instances and no others: give --instance-type the plan's instance type, and create once the plan is
active. update and configure keep the plan. AWS starts stopping the plan's instances 30 minutes before
each of its reserved blocks ends, and the endpoint stops serving.
"""

from __future__ import annotations

import argparse
import os
import re
import time

from botocore.exceptions import ClientError, NoRegionError, WaiterError

import boto3

VARIANT = "AllTraffic"
# The GPU driver on the instance. The container needs 580, and instances default to an older one.
MACHINE_IMAGE = "al2023-ami-sagemaker-inference-gpu-4-1"
# What the image does with an instance's GPUs (its aio-gpu-layout.sh; the two agree): the turn
# detector and word timestamps take theirs, every other GPU runs the model and takes
# STREAMS_PER_GPU, and each of the turn detector's serves TURN_DETECTOR_STREAMS of those streams.
# STREAMS_PER_GPU is one figure for every use, under the lowest case measured (on a B300 lower still:
# an instance's streams share its CPU); TURN_DETECTOR_STREAMS is what that GPU's memory holds.
GPUS = {
    "ml.p5en.48xlarge": ("H200", 8),
    "ml.p5e.48xlarge": ("H200", 8),
    "ml.p5.48xlarge": ("H100", 8),
    "ml.p5.4xlarge": ("H100", 1),
    "ml.p6-b300.48xlarge": ("B300", 8),
}
STREAMS_PER_GPU = {"H200": 135, "H100": 75, "B300": 300}
TURN_DETECTOR_STREAMS = {"H200": 200, "H100": 90, "B300": 400}
# Another instance is added when the streams on each pass this share of what one takes, unless scale
# --add-at gives a number; it is ready about 10 minutes later.
SCALE_AT = 0.75
# What the image takes for a switch that is on (its aio_switch).
ON = {"on", "1", "true", "yes"}
# A version's tags: the version it replaced, which back returns to, and the streams a GPU of its model
# package takes by default and a GPU of its turn detector serves, which its plan, split and scaling use
# (a later deploy.py may know other numbers).
BEFORE = "deploy-py-before"
PER_GPU = "deploy-py-per-gpu"
PER_TURN_GPU = "deploy-py-per-turn-detector-gpu"
# On a version whose model was given no settings, which runs the image's defaults (are_image_defaults).
IMAGE_DEFAULTS = "deploy-py-image-defaults"
# The first version whose image applies the default settings itself, as a model of an AWS Marketplace
# subscription, which takes none, needs.
FIRST_IMAGE_DEFAULTS = "20261222c"
# On the endpoint: the streams scale --add-at gave, which update, configure and back keep.
ADD_AT = "deploy-py-add-at"


class Endpoint:
    """The endpoint and its versions: each one a model and an endpoint configuration, both named
    <endpoint>-<time of creation>."""

    def __init__(self, name: str, region: str | None = None):
        self.name = name
        self._sagemaker = boto3.client("sagemaker", region_name=region)
        self._scaling = boto3.client("application-autoscaling", region_name=region)
        self._resource = f"endpoint/{name}/variant/{VARIANT}"

    def create(
        self, model_package: str, role: str, instance_type: str, settings: dict, reservation: str | None = None
    ) -> None:
        if self._exists():  # before anything is made for it
            raise SystemExit(f"{self.name} exists: change it with configure or update, or give another --name")
        settings = placed(instance_type, settings)
        show(instance_type, settings)
        capacity = None
        if reservation is not None:  # an empty ARN is refused, not deployed on demand
            capacity = {"CapacityReservationPreference": "capacity-reservations-only", "MlReservationArn": reservation}
        version = self._add_version(model_package, role, instance_type, settings, capacity=capacity)
        self._sagemaker.create_endpoint(EndpointName=self.name, EndpointConfigName=version)
        self._wait("about 15 minutes")

    def scale(self, at_least: int, at_most: int, never_in: bool, add_at: float | None = None) -> None:
        """Adds instances once the streams on each pass add_at, SCALE_AT of what one takes by default, and
        removes them as they shrink unless never_in: an instance that goes away ends the calls on it, which
        the sample client then reconnects."""
        streams = self._streams()
        if add_at is not None and add_at >= streams:
            raise SystemExit(f"--add-at {add_at:g}: give fewer than the {streams} streams an instance takes")
        given, add_at = add_at, streams * SCALE_AT if add_at is None else add_at
        target = {
            "ServiceNamespace": "sagemaker",
            "ResourceId": self._resource,
            "ScalableDimension": "sagemaker:variant:DesiredInstanceCount",
        }
        self._scaling.register_scalable_target(**target, MinCapacity=at_least, MaxCapacity=at_most)
        self._scaling.put_scaling_policy(
            **target,
            PolicyName=f"{self.name}-streams",
            PolicyType="TargetTrackingScaling",
            TargetTrackingScalingPolicyConfiguration={
                "TargetValue": add_at,
                "PredefinedMetricSpecification": {
                    "PredefinedMetricType": "SageMakerVariantConcurrentRequestsPerModelHighResolution"
                },
                "ScaleOutCooldown": 60,
                "ScaleInCooldown": 600,
                "DisableScaleIn": never_in,
            },
        )
        endpoint = self._sagemaker.describe_endpoint(EndpointName=self.name)["EndpointArn"]
        if given is None:
            self._sagemaker.delete_tags(ResourceArn=endpoint, TagKeys=[ADD_AT])
        else:
            self._sagemaker.add_tags(ResourceArn=endpoint, Tags=[{"Key": ADD_AT, "Value": str(int(given))}])
        removed = "kept when they shrink" if never_in else "removed as they shrink"
        print(f"{self.name}: {at_least} to {at_most} instances, added past {add_at:g} streams on each, {removed}")

    def update(self, model_package: str, role: str) -> None:
        running = self._running()
        variant, settings = running["ProductionVariants"][0], self._settings()
        show(variant["InstanceType"], settings)
        before, capacity = running["EndpointConfigName"], variant.get("CapacityReservationConfig")
        self._switch(
            self._add_version(model_package, role, variant["InstanceType"], settings, before, capacity=capacity)
        )

    def configure(self, settings: dict) -> None:
        running = self._running()
        variant = running["ProductionVariants"][0]
        model = self._sagemaker.describe_model(ModelName=variant["ModelName"])
        tags = self._tags(running)  # the same model package: its own defaults
        per_gpu, per_turn_gpu = int(tags.get(PER_GPU, 0)), int(tags.get(PER_TURN_GPU, 0))
        settings = placed(variant["InstanceType"], settings, per_gpu, per_turn_gpu)
        show(variant["InstanceType"], settings, per_gpu, per_turn_gpu)
        package, role = model["PrimaryContainer"]["ModelPackageName"], model["ExecutionRoleArn"]
        before, capacity = running["EndpointConfigName"], variant.get("CapacityReservationConfig")
        self._switch(
            self._add_version(package, role, variant["InstanceType"], settings, before, per_gpu, capacity, per_turn_gpu)
        )

    def back(self) -> None:
        """To the version the running one replaced: never to one that did not start, or that back left."""
        running = self._running()
        before = self._tags(running).get(BEFORE)
        if not before:
            raise SystemExit(f"{running['EndpointConfigName']} is the first version of {self.name}")
        self._switch(before)

    def delete(self) -> None:
        """Deletes what costs money. The versions are free and stay."""
        self._sagemaker.delete_endpoint(EndpointName=self.name)

    def _add_version(
        self,
        model_package: str,
        role: str,
        instance_type: str,
        settings: dict,
        before: str = "",
        per_gpu: int = 0,
        capacity: dict | None = None,
        per_turn_gpu: int = 0,
    ) -> str:
        version = f"{self.name}-{time.strftime('%Y%m%d%H%M%S', time.gmtime())}"
        model = {"ModelName": version, "ExecutionRoleArn": role, "EnableNetworkIsolation": True}
        container = {"ModelPackageName": model_package}
        # Settings the version's image applies by itself go unsent: a model of an AWS Marketplace
        # subscription takes no environment, not even an empty one.
        defaults = are_image_defaults(instance_type, settings, per_gpu, per_turn_gpu)
        given = bool(settings) and not (defaults and has_image_defaults(instance_type, model_package))
        try:
            environment = {"Environment": settings} if given else {}
            self._sagemaker.create_model(**model, PrimaryContainer={**container, **environment})
        except ClientError as error:
            if "subscribed from AWS Marketplace" not in str(error):
                raise
            if defaults:
                raise SystemExit(
                    f"Without settings this version has no turn detector: use transcribe-stream-2-"
                    f"{FIRST_IMAGE_DEFAULTS} or later, whose image turns it on itself"
                ) from None
            raise SystemExit(
                "An AWS Marketplace subscription takes no settings for now: it runs the defaults. Create "
                "without settings; configure has nothing to change on it; before update moves an endpoint "
                "with settings to it, run configure with none (README, Settings)"
            ) from None
        variant = {
            "VariantName": VARIANT,
            "ModelName": version,
            "InstanceType": instance_type,
            "InitialInstanceCount": 1,
            "InferenceAmiVersion": MACHINE_IMAGE,
            # Each new stream to the instance with the fewest, instead of a random one.
            "RoutingConfig": {"RoutingStrategy": "LEAST_OUTSTANDING_REQUESTS"},
            # The weights are about 43 GB; the defaults give up too early.
            "ModelDataDownloadTimeoutInSeconds": 1800,
            "ContainerStartupHealthCheckTimeoutInSeconds": 1200,
        }
        if capacity:
            variant["CapacityReservationConfig"] = capacity
        gpu = GPUS[instance_type][0]
        tags = [
            {"Key": PER_GPU, "Value": str(per_gpu or STREAMS_PER_GPU[gpu])},
            {"Key": PER_TURN_GPU, "Value": str(per_turn_gpu or TURN_DETECTOR_STREAMS[gpu])},
        ]
        if before:
            tags.append({"Key": BEFORE, "Value": before})
        if not given:
            tags.append({"Key": IMAGE_DEFAULTS, "Value": "true"})
        self._sagemaker.create_endpoint_config(EndpointConfigName=version, ProductionVariants=[variant], Tags=tags)
        return version

    def _running(self) -> dict:
        endpoint = self._sagemaker.describe_endpoint(EndpointName=self.name)
        return self._sagemaker.describe_endpoint_config(EndpointConfigName=endpoint["EndpointConfigName"])

    def _streams(self) -> int:
        """What an instance of the running version takes at once."""
        running = self._running()
        per_gpu = int(self._tags(running).get(PER_GPU, 0))  # none on a version deploy.py did not make
        return gpu_plan(running["ProductionVariants"][0]["InstanceType"], self._settings(), per_gpu)[-1]

    def _tags(self, config: dict) -> dict:
        tags = self._sagemaker.list_tags(ResourceArn=config["EndpointConfigArn"])["Tags"]
        return {tag["Key"]: tag["Value"] for tag in tags}

    def _settings(self) -> dict:
        """The running version's settings: those its model was given, the rest the image's defaults. On
        eight GPUs an image older than FIRST_IMAGE_DEFAULTS has none for the turn detector: left out, it
        meant none, or one GPU for it."""
        running = self._running()
        variant = running["ProductionVariants"][0]
        if self._tags(running).get(IMAGE_DEFAULTS):
            return placed(variant["InstanceType"], {})
        container = self._sagemaker.describe_model(ModelName=variant["ModelName"])["PrimaryContainer"]
        given = container.get("Environment", {})
        if has_image_defaults(variant["InstanceType"], container.get("ModelPackageName", "")):
            return placed(variant["InstanceType"], given)
        if GPUS.get(variant["InstanceType"], ("", 1))[1] > 1:
            given = {"AIO_ATD": "off", **given}
            if given["AIO_ATD"] in ON:
                given = {"AIO_ATD_GPUS": "1", **given}
        return given

    def _switch(self, version: str) -> None:
        """SageMaker starts a second set of instances on this version, moves new streams to it at
        once and stops the first set, whose calls end at their next pause or within 15 seconds. Until
        then your quota has to hold both."""
        self._sagemaker.update_endpoint(
            EndpointName=self.name,
            EndpointConfigName=version,
            RetainAllVariantProperties=True,  # the current number of instances
        )
        self._wait("about 15 minutes")
        # A version that does not start leaves the endpoint in service on the one before.
        endpoint = self._sagemaker.describe_endpoint(EndpointName=self.name)
        if endpoint["EndpointConfigName"] != version:
            raise SystemExit(
                f"{version} did not start, still on {endpoint['EndpointConfigName']}: "
                f"{endpoint.get('FailureReason', '')}"
            )
        self._rescale()

    def _policy(self) -> dict | None:
        policies = self._scaling.describe_scaling_policies(
            ServiceNamespace="sagemaker", ResourceId=self._resource, PolicyNames=[f"{self.name}-streams"]
        )["ScalingPolicies"]
        return policies[0]["TargetTrackingScalingPolicyConfiguration"] if policies else None

    def _rescale(self) -> None:
        """Points the scaling policy, if there is one, at what an instance of this version takes, keeping
        what scale --add-at gave while an instance takes more."""
        targets = self._scaling.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[self._resource])
        policy = self._policy()
        if targets["ScalableTargets"] and policy is not None:
            target = targets["ScalableTargets"][0]
            endpoint = self._sagemaker.describe_endpoint(EndpointName=self.name)["EndpointArn"]
            tags = {tag["Key"]: tag["Value"] for tag in self._sagemaker.list_tags(ResourceArn=endpoint)["Tags"]}
            add_at = int(tags[ADD_AT]) if ADD_AT in tags else None
            if add_at != policy["TargetValue"]:  # no tag, or one an older deploy.py's scale left behind
                add_at = None
            elif add_at >= self._streams():
                print(f"--add-at {add_at:g} is not below what an instance of this version takes: back to the default")
                add_at = None
            self.scale(target["MinCapacity"], target["MaxCapacity"], policy.get("DisableScaleIn", False), add_at)

    def _exists(self) -> bool:
        try:
            self._sagemaker.describe_endpoint(EndpointName=self.name)
        except ClientError as error:
            if "Could not find endpoint" in str(error):
                return False
            raise
        return True

    def _wait(self, how_long: str) -> None:
        print(f"waiting for {self.name}, {how_long}")
        try:
            self._sagemaker.get_waiter("endpoint_in_service").wait(
                EndpointName=self.name, WaiterConfig={"Delay": 30, "MaxAttempts": 120}
            )
        except WaiterError:  # AWS's own reason, such as no free machine of that type, when it gives one
            reason = self._sagemaker.describe_endpoint(EndpointName=self.name).get("FailureReason")
            if not reason:
                raise
            raise SystemExit(f"{self.name} did not start: {reason}") from None
        print(f"{self.name} is in service")


def gpu_plan(instance_type: str, settings: dict, per_gpu: int = 0) -> tuple[str, int, int, int, int]:
    """What the image does with an instance's GPUs: the GPU, and how many run the turn detector,
    word timestamps and the model; then the streams an instance takes at once. per_gpu: the model
    package's default, when it is not this deploy.py's."""
    if instance_type not in GPUS:
        raise SystemExit(f"{instance_type}: the model runs on {', '.join(GPUS)}")
    gpu, count = GPUS[instance_type]
    turn = int(settings.get("AIO_ATD_GPUS", 1)) if settings.get("AIO_ATD") in ON else 0
    timestamps = 1 if settings.get("AIO_ALIGNER") in ON else 0
    model = count - turn - timestamps
    if model < 1:
        raise SystemExit(f"{instance_type} has {count} GPUs: the turn detector and word timestamps take their own")
    streams = model * int(settings.get("AIO_SESSIONS_PER_GPU") or per_gpu or STREAMS_PER_GPU[gpu])
    return gpu, turn, timestamps, model, streams


def turn_detector_serves(gpu: str, turn: int, settings: dict, per_turn_gpu: int = 0) -> int:
    return turn * int(settings.get("ATD_CONCURRENCY") or per_turn_gpu or TURN_DETECTOR_STREAMS[gpu])


def are_image_defaults(instance_type: str, settings: dict, per_gpu: int = 0, per_turn_gpu: int = 0) -> bool:
    """Whether the settings are what the image does with none given (its aio-gpu-layout.sh, from
    FIRST_IMAGE_DEFAULTS on): the turn detector on four of eight GPUs, and its model package's streams
    per GPU. A subscription's model, which takes no settings, gets these."""
    gpu, count = GPUS[instance_type]
    image = {"AIO_ATD": "off", "AIO_ALIGNER": "off", "AIO_SESSIONS_PER_GPU": str(per_gpu or STREAMS_PER_GPU[gpu])}
    if count >= 8:
        turn = str(per_turn_gpu or TURN_DETECTOR_STREAMS[gpu])
        image |= {"AIO_ATD": "on", "AIO_ATD_GPUS": "4", "ATD_CONCURRENCY": turn}
    return {**image, **settings} == image


def has_image_defaults(instance_type: str, model_package: str) -> bool:
    """Whether the version's image applies are_image_defaults' settings itself: every version on one GPU,
    and with eight, FIRST_IMAGE_DEFAULTS and later (the version is in the package's name)."""
    dated = re.search(r"-(20\d{6}[a-z]?)-", model_package)
    return GPUS[instance_type][1] == 1 or bool(dated and dated.group(1) >= FIRST_IMAGE_DEFAULTS)


def placed(instance_type: str, settings: dict, per_gpu: int = 0, per_turn_gpu: int = 0) -> dict:
    """The settings, with the turn detector on when they leave it out on an instance type with room for
    it, and its GPUs when it is on without a number: the fewest that serve every stream the model's
    GPUs take, but never more than run the model. Past what they serve, a stream ends its turns with
    rt-asr's own model, on the CPU."""
    if "AIO_ATD" not in settings and GPUS.get(instance_type, ("", 1))[1] > 1:
        settings = {**settings, "AIO_ATD": "on"}
    if settings.get("AIO_ATD") not in ON or "AIO_ATD_GPUS" in settings or instance_type not in GPUS:
        return settings  # gpu_plan() names the instance types it knows
    gpu, count = GPUS[instance_type]
    shared = count - (1 if settings.get("AIO_ALIGNER") in ON else 0)  # the model's and the turn detector's
    per_model_gpu = int(settings.get("AIO_SESSIONS_PER_GPU") or per_gpu or STREAMS_PER_GPU[gpu])
    most = max(1, shared // 2)

    def serves_all(turn: int) -> bool:
        return turn_detector_serves(gpu, turn, settings, per_turn_gpu) >= (shared - turn) * per_model_gpu

    turn = next((n for n in range(1, most) if serves_all(n)), most)
    return {**settings, "AIO_ATD_GPUS": str(turn)}


def show(instance_type: str, settings: dict, per_gpu: int = 0, per_turn_gpu: int = 0) -> None:
    gpu, turn, timestamps, model, streams = gpu_plan(instance_type, settings, per_gpu)
    print(
        f"{instance_type}, {GPUS[instance_type][1]} {gpu}: the model on {model}, the turn detector on {turn}, "
        f"word timestamps on {timestamps}; each instance takes {streams} streams at once"
    )
    if turn:
        served = turn_detector_serves(gpu, turn, settings, per_turn_gpu)
        if served >= streams:
            print("the turn detector serves every one of them")
        else:
            print(f"the turn detector serves {served} of them; the others end their turns as without it")


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value}: give 1 or more")
    return number


def settings(args: argparse.Namespace) -> dict:
    chosen = {}
    if args.no_turn_detector:
        chosen["AIO_ATD"] = "off"
    elif args.turn_detector is not None:
        chosen["AIO_ATD"] = "on"
        if args.turn_detector:  # 0: as many as placed() gives, once the instance type is known
            chosen["AIO_ATD_GPUS"] = str(args.turn_detector)
    if args.word_timestamps:
        chosen["AIO_ALIGNER"] = "on"
    if args.sessions_per_gpu:
        chosen["AIO_SESSIONS_PER_GPU"] = str(args.sessions_per_gpu)
    if args.turn_detector_sessions:
        chosen["ATD_CONCURRENCY"] = str(args.turn_detector_sessions)
    return chosen


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="transcribe-stream-2", help="the endpoint (default transcribe-stream-2)")
    # boto3 reads AWS_DEFAULT_REGION but not AWS_REGION, which the AWS CLI and realtime.mjs read first.
    parser.add_argument(
        "--region",
        default=os.environ.get("AWS_REGION") or None,
        help="default: AWS_REGION, else the one your AWS configuration names",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    version = argparse.ArgumentParser(add_help=False)
    version.add_argument("--model-package", required=True)
    version.add_argument("--role", required=True)
    chosen = argparse.ArgumentParser(add_help=False)
    turn = chosen.add_mutually_exclusive_group()
    # Without a number, as many GPUs as serve every stream: placed().
    turn.add_argument(
        "--turn-detector",
        nargs="?",
        const=0,
        type=int,
        choices=(1, 2, 3, 4),
        metavar="GPUS",
        help="the turn detector, on GPUs of its own: as many as serve every stream but never more than run the model, "
        "or GPUS (1 to 4); on by default on an 8-GPU instance type",
    )
    turn.add_argument(
        "--no-turn-detector",
        action="store_true",
        help="no turn detector on an 8-GPU instance type: the model gets its GPUs, and turns end on the CPU",
    )
    chosen.add_argument(
        "--word-timestamps",
        action="store_true",
        help="word timestamps and results.primary_speaker, on a GPU of its own",
    )
    chosen.add_argument(
        "--sessions-per-gpu",
        type=positive,
        help="streams each GPU that runs the model takes; the default is one figure for every use: load-test yours "
        "(README, Capacity)",
    )
    chosen.add_argument(
        "--turn-detector-sessions",
        type=positive,
        help="streams each turn detector GPU serves; the default is what its memory holds: a higher number serves no more",
    )
    machine = argparse.ArgumentParser(add_help=False)
    machine.add_argument("--instance-type", default="ml.p5en.48xlarge", choices=tuple(GPUS))
    commands.add_parser("plan", parents=[machine, chosen])
    create = commands.add_parser("create", parents=[version, machine, chosen])
    create.add_argument(
        "--reservation", metavar="ARN", help="a SageMaker training plan for endpoints: its instances only"
    )
    commands.add_parser("update", parents=[version])
    commands.add_parser("configure", parents=[chosen])
    scale = commands.add_parser("scale")
    scale.add_argument("--min", type=int, required=True)
    scale.add_argument("--max", type=int, required=True)
    scale.add_argument(
        "--add-at",
        type=positive,
        metavar="STREAMS",
        help="the streams on each instance past which instances are added (default: three quarters of what one takes)",
    )
    scale.add_argument("--never-scale-in", action="store_true")
    commands.add_parser("back")
    commands.add_parser("delete")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.command == "plan":  # before any AWS client: it needs no account or region
        show(args.instance_type, placed(args.instance_type, settings(args)))
        return
    try:
        endpoint = Endpoint(args.name, args.region)
    except NoRegionError:
        raise SystemExit(
            "No AWS region: give --region, or set AWS_REGION or a region in your AWS configuration"
        ) from None
    if args.command == "create":
        endpoint.create(args.model_package, args.role, args.instance_type, settings(args), args.reservation)
    elif args.command == "update":
        endpoint.update(args.model_package, args.role)
    elif args.command == "configure":
        endpoint.configure(settings(args))
    elif args.command == "scale":
        endpoint.scale(args.min, args.max, args.never_scale_in, args.add_at)
    elif args.command == "back":
        endpoint.back()
    else:
        endpoint.delete()


if __name__ == "__main__":
    main()
