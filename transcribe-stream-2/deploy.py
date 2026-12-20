#!/usr/bin/env python3
"""Run Fish Audio transcribe-stream-2 on a SageMaker endpoint in your own AWS account.

    python deploy.py plan [--instance-type <type>] [settings]    what an instance takes; deploys nothing
    python deploy.py create --model-package <arn> --role <arn> [--instance-type <type>] [--reservation <arn>] [settings]
    python deploy.py scale --min 1 --max 4 [--never-scale-in]    instances
    python deploy.py update --model-package <arn> --role <arn>    another version, same settings
    python deploy.py configure [settings]                         the same version, other settings
    python deploy.py back                                         to the version before
    python deploy.py delete

Settings: --turn-detector takes GPUs of its own: 2, or the number given (1 to 4). Each of them serves
a set number of streams (--turn-detector-sessions), and a stream that starts while they serve all
they can has no turn detector for its whole session: its turns end about a second later, with no
eager end of turn, and every turn is the caller's, a backchannel such as "mm-hm" or a TV in the
background too. 2 serve every stream on ml.p5.48xlarge and ml.p6-b300.48xlarge. On ml.p5en.48xlarge
they serve 320 of the 480 streams an instance takes; --turn-detector 3 serves every one of the 400 it
then takes, for about a fifth more instances for the same calls. --word-timestamps takes one more
GPU. Both need an 8-GPU instance type. Every other GPU runs the model, and an instance takes what they
take together. Change what a GPU takes with --sessions-per-gpu (about half for clients that ask for
drafts). configure takes the whole set, as create does: a setting left out goes back to its default.

What an instance takes at the defaults, as plan prints it:

    python deploy.py plan                                          ml.p5en.48xlarge, 8 H200: 640
    python deploy.py plan --turn-detector                          480, 320 with the turn detector
    python deploy.py plan --turn-detector 3                        400, all with the turn detector
    python deploy.py plan --turn-detector --word-timestamps        400, 320 with the turn detector
    python deploy.py plan --turn-detector --sessions-per-gpu 40    240, all: clients that ask for drafts
    python deploy.py plan --instance-type ml.p5.48xlarge --turn-detector         8 H100: 288, all
    python deploy.py plan --instance-type ml.p6-b300.48xlarge --turn-detector    8 B300: 672, all
    python deploy.py plan --instance-type ml.p5.4xlarge                          1 H100: 48

The model package ARN comes from your AWS Marketplace subscription and names a version in one
region. The role is one SageMaker can assume, with the AmazonSageMakerFullAccess policy.

With --reservation, the ARN of a SageMaker training plan for endpoints, the endpoint runs on the plan's
instances and no others: give --instance-type the plan's instance type, and create once the plan is
active. update and configure keep the plan. AWS starts stopping the plan's instances 30 minutes before
each of its reserved blocks ends, and the endpoint stops serving.
"""

from __future__ import annotations

import argparse
import time

import boto3

VARIANT = "AllTraffic"
# The GPU driver on the instance. The container needs 580, and instances default to an older one.
MACHINE_IMAGE = "al2023-ami-sagemaker-inference-gpu-4-1"
# What the image does with an instance's GPUs (its aio-gpu-layout.sh; the two agree): the turn
# detector and word timestamps take theirs, every other GPU runs the model and takes
# STREAMS_PER_GPU, and each of the turn detector's serves TURN_DETECTOR_STREAMS of those streams.
GPUS = {
    "ml.p5en.48xlarge": ("H200", 8),
    "ml.p5.48xlarge": ("H100", 8),
    "ml.p5.4xlarge": ("H100", 1),
    "ml.p6-b300.48xlarge": ("B300", 8),
}
STREAMS_PER_GPU = {"H200": 80, "H100": 48, "B300": 112}
TURN_DETECTOR_STREAMS = {"H200": 160, "H100": 160, "B300": 400}
# Another instance is added when the streams on each pass this share of what one takes; it is
# ready about 10 minutes later.
SCALE_AT = 0.75
# What the image takes for a switch that is on (its aio_switch).
ON = {"on", "1", "true", "yes"}
# A version's tags: the version it replaced, which back returns to, and the streams a GPU of its model
# package takes by default, which its plan and scaling use (a later deploy.py may know another number).
BEFORE = "deploy-py-before"
PER_GPU = "deploy-py-per-gpu"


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
        capacity = None
        if reservation is not None:  # an empty ARN is refused, not deployed on demand
            capacity = {"CapacityReservationPreference": "capacity-reservations-only", "MlReservationArn": reservation}
        version = self._add_version(model_package, role, instance_type, settings, capacity=capacity)
        self._sagemaker.create_endpoint(EndpointName=self.name, EndpointConfigName=version)
        self._wait("about 15 minutes")

    def scale(self, at_least: int, at_most: int, never_in: bool) -> None:
        """Adds instances as the streams grow, and removes them as they shrink unless never_in: an
        instance that goes away ends the calls on it, which the sample client then reconnects."""
        running = self._running()
        per_gpu = int(self._tags(running).get(PER_GPU, 0))  # none on a version deploy.py did not make
        streams = gpu_plan(running["ProductionVariants"][0]["InstanceType"], self._settings(), per_gpu)[-1]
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
                "TargetValue": streams * SCALE_AT,
                "PredefinedMetricSpecification": {
                    "PredefinedMetricType": "SageMakerVariantConcurrentRequestsPerModelHighResolution"
                },
                "ScaleOutCooldown": 60,
                "ScaleInCooldown": 600,
                "DisableScaleIn": never_in,
            },
        )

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
        per_gpu = int(self._tags(running).get(PER_GPU, 0))  # the same model package: its own default
        show(variant["InstanceType"], settings, per_gpu)
        package, role = model["PrimaryContainer"]["ModelPackageName"], model["ExecutionRoleArn"]
        before, capacity = running["EndpointConfigName"], variant.get("CapacityReservationConfig")
        self._switch(self._add_version(package, role, variant["InstanceType"], settings, before, per_gpu, capacity))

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
    ) -> str:
        version = f"{self.name}-{time.strftime('%Y%m%d%H%M%S', time.gmtime())}"
        self._sagemaker.create_model(
            ModelName=version,
            ExecutionRoleArn=role,
            PrimaryContainer={"ModelPackageName": model_package, "Environment": settings},
            EnableNetworkIsolation=True,
        )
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
        tags = [{"Key": PER_GPU, "Value": str(per_gpu or STREAMS_PER_GPU[GPUS[instance_type][0]])}]
        if before:
            tags.append({"Key": BEFORE, "Value": before})
        self._sagemaker.create_endpoint_config(EndpointConfigName=version, ProductionVariants=[variant], Tags=tags)
        return version

    def _running(self) -> dict:
        endpoint = self._sagemaker.describe_endpoint(EndpointName=self.name)
        return self._sagemaker.describe_endpoint_config(EndpointConfigName=endpoint["EndpointConfigName"])

    def _tags(self, config: dict) -> dict:
        tags = self._sagemaker.list_tags(ResourceArn=config["EndpointConfigArn"])["Tags"]
        return {tag["Key"]: tag["Value"] for tag in tags}

    def _settings(self) -> dict:
        model = self._running()["ProductionVariants"][0]["ModelName"]
        return self._sagemaker.describe_model(ModelName=model)["PrimaryContainer"].get("Environment", {})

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

    def _rescale(self) -> None:
        """Points the scaling policy, if there is one, at what an instance of this version takes."""
        targets = self._scaling.describe_scalable_targets(ServiceNamespace="sagemaker", ResourceIds=[self._resource])
        policies = self._scaling.describe_scaling_policies(
            ServiceNamespace="sagemaker", ResourceId=self._resource, PolicyNames=[f"{self.name}-streams"]
        )
        if targets["ScalableTargets"] and policies["ScalingPolicies"]:
            target = targets["ScalableTargets"][0]
            config = policies["ScalingPolicies"][0]["TargetTrackingScalingPolicyConfiguration"]
            self.scale(target["MinCapacity"], target["MaxCapacity"], config.get("DisableScaleIn", False))

    def _wait(self, how_long: str) -> None:
        print(f"waiting for {self.name}, {how_long}")
        self._sagemaker.get_waiter("endpoint_in_service").wait(
            EndpointName=self.name, WaiterConfig={"Delay": 30, "MaxAttempts": 120}
        )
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


def turn_detector_serves(gpu: str, turn: int, settings: dict) -> int:
    return turn * int(settings.get("ATD_CONCURRENCY") or TURN_DETECTOR_STREAMS[gpu])


def show(instance_type: str, settings: dict, per_gpu: int = 0) -> None:
    gpu, turn, timestamps, model, streams = gpu_plan(instance_type, settings, per_gpu)
    print(
        f"{instance_type}, {GPUS[instance_type][1]} {gpu}: the model on {model}, the turn detector on {turn}, "
        f"word timestamps on {timestamps}; each instance takes {streams} streams at once"
    )
    if turn:
        served = turn_detector_serves(gpu, turn, settings)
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
    if args.turn_detector:
        chosen["AIO_ATD"] = "on"
        if args.turn_detector > 1:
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
    parser.add_argument("--region", help="default: the one your AWS configuration names")
    commands = parser.add_subparsers(dest="command", required=True)
    version = argparse.ArgumentParser(add_help=False)
    version.add_argument("--model-package", required=True)
    version.add_argument("--role", required=True)
    chosen = argparse.ArgumentParser(add_help=False)
    # Without a number, 2 GPUs: what they serve on each instance type is in the module docstring.
    chosen.add_argument("--turn-detector", nargs="?", const=2, type=int, choices=(1, 2, 3, 4), metavar="GPUS")
    chosen.add_argument("--word-timestamps", action="store_true")
    chosen.add_argument("--sessions-per-gpu", type=positive)
    chosen.add_argument("--turn-detector-sessions", type=positive)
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
    scale.add_argument("--never-scale-in", action="store_true")
    commands.add_parser("back")
    commands.add_parser("delete")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.command == "plan":  # before any AWS client: it needs no account or region
        show(args.instance_type, settings(args))
        return
    endpoint = Endpoint(args.name, args.region)
    if args.command == "create":
        chosen = settings(args)
        show(args.instance_type, chosen)
        endpoint.create(args.model_package, args.role, args.instance_type, chosen, args.reservation)
    elif args.command == "update":
        endpoint.update(args.model_package, args.role)
    elif args.command == "configure":
        endpoint.configure(settings(args))
    elif args.command == "scale":
        endpoint.scale(args.min, args.max, args.never_scale_in)
    elif args.command == "back":
        endpoint.back()
    else:
        endpoint.delete()


if __name__ == "__main__":
    main()
