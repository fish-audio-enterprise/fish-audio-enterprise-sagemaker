# transcribe-stream-2 on Amazon SageMaker

Realtime speech to text from Fish Audio on a SageMaker real-time endpoint in your AWS account,
bought on AWS Marketplace and billed on your AWS bill. The endpoint has no
network: audio and text stay in your account.

| File | What it is |
| --- | --- |
| `deploy.py` | Plans, creates, configures, scales, updates and deletes the endpoint |
| `realtime.mjs` | A sample client: transcribes a recording at the speed it was spoken |
| `transcribe_stream_2_on_sagemaker.ipynb` | In Python: deploys, transcribes `sample.wav` on one stream and deletes, without the new streams and reconnects of `realtime.mjs` |
| `sample.wav`, `sample-output.json` | A recording, and the messages the endpoint answers it with (word timestamps on, drafts off) |

An AI coding assistant can start from [`AGENTS.md`](../AGENTS.md).

## Deploy

1. Subscribe on AWS Marketplace, which needs no approval from us, then copy the model package ARN of the
   version (`transcribe-stream-2-20261222c` or later) and AWS Region you want. A subscription runs the
   defaults, with no [settings](#settings), for now. If the product page does not open for your AWS
   account, send the account's 12-digit ID to support@fish.audio.
2. Ask for an endpoint quota of the instance type you run, `<instance type> for endpoint usage` in
   Service Quotas: `ml.p5en.48xlarge` for eight H200 (the default), `ml.p5e.48xlarge` for eight H200,
   `ml.p5.48xlarge` for eight H100, `ml.p5.4xlarge` for one H100, or `ml.p6-b300.48xlarge` for eight
   B300. Updating an endpoint starts a second set of instances first, so ask for twice the most
   instances you will run (your `scale --max`).
3. A role SageMaker can assume, with the `AmazonSageMakerFullAccess` policy.

```bash
pip install --upgrade "boto3[crt]"
python deploy.py create --model-package <arn> --role <arn>
python deploy.py scale --min 1 --max 4
```

boto3 needs its `crt` extra to use credentials from `aws login`. `create` runs the endpoint
`transcribe-stream-2` on `ml.p5en.48xlarge`, in the region your AWS
configuration names; `--instance-type` picks another of the five, and `--name` and `--region`, before
the command, another name and region (`python deploy.py --region us-west-2 create ...`); give them to
every later command too. Put the
[settings](#settings) you want on its line too (none with an AWS Marketplace subscription, for now):
changing them later starts new instances.
`deploy.py` names the GPU driver the container needs (`InferenceAmiVersion`
`al2023-ami-sagemaker-inference-gpu-4-1`), the time an instance may take to download the weights and
start (`ModelDataDownloadTimeoutInSeconds` 1800, `ContainerStartupHealthCheckTimeoutInSeconds`
1200), the routing, and with `scale` the automatic scaling. For calls that must not be cut, add
`--never-scale-in` each time you run `scale`: removing an instance ends the calls on it.

To run on instances you reserved with a SageMaker training plan for endpoints, for one of the five
instance types, add `--reservation <plan ARN>` and `--instance-type <the plan's instance type>` to
`create`, once the plan is active: the endpoint then runs on the plan's instances and no others, and
`update` and `configure` keep the plan. Keep `scale --max` within the instances the plan holds, and
reserve twice the instances you run if you will `update` or `configure`: they start the new version's
instances before the old ones stop, and with no instance free in the plan they fail and leave the
endpoint on the version it was on. AWS
starts stopping the plan's instances 30 minutes before each of its reserved blocks ends, and the
endpoint stops serving.

## Check it

`create` returns once the endpoint is in service, about 15 minutes after it starts. Then transcribe
the sample recording with it, with Node.js 20 or later:

```bash
npm install
node realtime.mjs transcribe-stream-2 sample.wav
```

The client prints each turn's text when it is committed, then one JSON line with the whole text and
the seconds of audio sent; `sample-output.json` holds the endpoint's messages for the same recording.
It calls the endpoint in the region of `AWS_REGION` or of your AWS profile. Each instance's log is in
CloudWatch, in the log group `/aws/sagemaker/Endpoints/<endpoint name>`: when it starts, it names the
GPUs and the streams the instance takes at once.

## Settings

A model package from an AWS Marketplace subscription takes none of these for now: AWS refuses
settings on it. Plan and deploy it without them, and it runs the defaults (version
`transcribe-stream-2-20261222c` and later); `deploy.py` stops before deploying it with any other.
Where this guide says to change a setting, plan on the defaults instead: if an instance serves fewer
streams well than it takes, keep more instances running with `scale --min` (and `--max` at least as
many), or open fewer streams at once; and leave `results.primary_speaker` out of a `config`.

| Setting | What | Default |
| --- | --- | --- |
| `--turn-detector [GPUS]` | The turn detector model, on GPUs of its own: as many as serve every stream but never more than run the model, or the number given (1 to 4). Turns end sooner, with `eager_end_of_turn`, `user_backchannel` and non-user turns (`user_turn: false`) | on, on an 8-GPU instance type |
| `--no-turn-detector` | No turn detector: the model on every GPU, so an instance takes about twice the streams, and turns end on the CPU about a second later, with none of the above | — |
| `--word-timestamps` | Each word's start and end, and `results.primary_speaker`, on a GPU of its own; a client asks for timestamps with `"results": {"ignore_timestamps": false}` in its `config` | off |
| `--sessions-per-gpu <n>` | Streams each GPU that runs the model takes at once | H200 135, H100 75, B300 300 |
| `--turn-detector-sessions <n>` | Streams each of the turn detector's GPUs serves at once: what its memory holds, so a higher number serves no more and `plan` counts streams it does not serve | H200 200, H100 90, B300 400 |

The turn detector and word timestamps need an 8-GPU instance type: `ml.p5.4xlarge` has neither, and
suits trying the model out. Without the turn detector, a voice-activity model alone starts each turn,
and it can miss whole turns of some robotic, formant-synthesis voices; natural speech is fine. The
remaining GPUs run the model,
and an instance takes what they take together; `scale` adds an instance when the streams on each pass
three quarters of it. At the defaults, an instance takes:

| Instance type | Default | `--word-timestamps` | `--no-turn-detector` |
| --- | --- | --- | --- |
| `ml.p5en.48xlarge`, 8 H200 (the default) | 540, the turn detector on 4 GPUs | 540, the turn detector on 3 | 1080 |
| `ml.p5e.48xlarge`, 8 H200 | 540, on 4 | 540, on 3 | 1080 |
| `ml.p5.48xlarge`, 8 H100 | 300, on 4 | 300, on 3: 270 with the turn detector | 600 |
| `ml.p6-b300.48xlarge`, 8 B300 | 1200, on 4 | 1200, on 3 | 2400 |
| `ml.p5.4xlarge`, 1 H100 | 75, no turn detector | needs 8 GPUs | 75 |

The turn detector gets as many GPUs as serve every stream the model's GPUs take,
but never more than run the model: the model's GPUs come first. A number gives it that many. A stream
that starts while they serve all they can has no turn detector for its whole session: its turns end,
on the CPU, about a second later, with no `eager_end_of_turn`, and every turn is the caller's, a
backchannel or a TV in the background too; nothing tells the client. Fewer GPUs take more streams an
instance, and not every one of them gets the turn detector: `python deploy.py plan --turn-detector 3`
prints 675 on `ml.p5en.48xlarge`, 600 with the turn detector. Try both with your own calls (see
[Capacity](#capacity)).

`python deploy.py plan` with your settings prints what an instance takes and how many of them the
turn detector serves, and deploys nothing; `create` prints the same before it deploys. The streams
per GPU are one default for every use, under the lowest case we measured: what a GPU carries depends
on the turn detector, drafts and how much of the time speakers talk (fewer when they talk more).
Load-test traffic like your clients' to find the limit for your use ([Capacity](#capacity)), and set
`--sessions-per-gpu` from it.

`configure` gives a running endpoint other settings, and its scaling follows. It takes the whole set,
as `create` does: a setting left out goes back to its default. To take 150 streams per GPU on an
H200 endpoint with no other settings, once your test showed it serves them well:

```bash
python deploy.py configure --sessions-per-gpu 150
```

## Capacity

An instance refuses streams past the number `create` prints, and scaling works from that number. How
many streams it serves well depends on your audio and on what your clients ask for, so measure it
with your own traffic before you plan for many: hold the endpoint at one instance (`scale --min 1
--max 1`) and add streams of your own recordings until the time from the end of a turn to its
`committed` message is longer than you accept, or until turns start to fail (an `error` of
`error_type` `engine_error`, which `realtime.mjs` prints as `error 500`, `503` or `504`, then a
`committed` with `degraded: true`). The instance refuses streams past its number: to go above the
default, raise `--sessions-per-gpu` with `configure` first, with your other settings. Measure on
settings where the turn detector, if on, serves every stream (`plan` says so): past what it serves,
turns end about a second later at any load.
Copies of `realtime.mjs` send recordings at the speed they were spoken, but print no timings. Take a
total below that point, divide it by the GPUs that ran the model in that test (`plan` prints how
many), round down, and set the result as `--sessions-per-gpu` with `configure`, with the other
settings you keep; `plan` shows the result first. For N calls at once, set `scale --max` to N divided
by three quarters of what an instance takes, rounded up. An added instance is ready about 10 minutes
later, so let `--min` cover your usual peak. For an estimate before you test, ask Fish Audio at
support@fish.audio.

## Transcribe

The client opens a bidirectional stream (`InvokeEndpointWithBidirectionalStream`) and sends the
messages of the Fish Audio realtime speech-to-text API, MessagePack-encoded: a `config`, then
`audio` once the session has started, then `audio_done`. Every message and config option is in the
[WebSocket reference](https://docs.fish.audio/api-reference/endpoint/websocket/asr-realtime). Here
they go over the stream, with no API key and no model header, and some need a setting above. A stream
that carries no message for 30 seconds is closed: while no audio is sent, send `keepalive`. The stream
goes to `runtime.sagemaker.<region>.amazonaws.com` on port 8443, not 443: let it through your
firewalls and proxies. Open the streams from your backend, in the endpoint's region, with credentials
allowed `sagemaker:InvokeEndpointWithBidirectionalStream` on the endpoint: from another continent the
network adds hundreds of milliseconds. Your end users never call the endpoint.

Text is written by default, numbers and symbols as written ("$25"); `"results": {"text_format":
"spoken"}` in the `config` gives it as spoken. Drafts come by default: the text of a turn while it is
spoken, and each turn committed sooner.

Copy the client into your application: it also

- continues a long call on a new stream, at the first pause after 25 minutes or at 28 minutes
  whatever is being said (the model ends a session at 29 minutes, and SageMaker a stream at 30);
- does the same before the credentials it signed the stream with expire, at the first pause once they
  have less than 4 minutes left or at 1 minute: AWS ends a stream at once, with no message, when the
  credentials that signed it expire, and temporary ones (a role, SSO, `aws login`) last from 15
  minutes to a few hours;
- connects again when an instance stops or is at its limit of streams, or a stream is lost, and then
  sends the audio since the last committed turn again, its last 90 seconds at most;
- stops when the endpoint refuses its `config` (an `error` with `code` 400): another stream would be
  refused too.

Either way the new stream is a new session: times (`*_ms`), turn and speaker numbers start over, and
what you sent with `context_add` and `configure`, and the current `agent_speaking`, must be sent again.

## Update and delete

`python deploy.py update --model-package <arn> --role <arn>` moves the endpoint to another version
with the same settings, `configure` to other settings, and `back` to the version before. Each starts the new version's instances first and sends new calls to them; the calls
in progress end at their next pause, or within 15 seconds with the words so far, and the client
connects them again. Each waits until the endpoint is in service, about 15 minutes, and only then
points the scaling at the new version: if you stop it sooner, run `scale` again once the endpoint is
in service. Take `deploy.py` from this repository again before `update`: the new version's
streams per GPU come from its table. `update` keeps the turn detector's GPUs: with the turn detector
on, `plan` with your settings and `--instance-type` shows the split the new version's streams per GPU
call for, and if it differs from what `update` printed, `configure` with those settings moves to it
(if it takes fewer streams an instance, raise `scale --min` first, as below). If the new version takes
fewer streams per instance (the turn
detector turned on, or fewer per GPU), the same number of instances cannot take back every call:
raise `scale --min` first, switch once `aws sagemaker describe-endpoint --endpoint-name <endpoint name>`
shows `InService` with the added instances, then run `scale` again with the `--min` you want.

`python deploy.py delete` deletes the endpoint, which is what costs money. Its versions, each a model
and an endpoint configuration, are free and stay. Calls in progress are not cut: they go on until they
end, and are billed, so stop your clients first.

## Data and security

- The model runs with network isolation: its container has no network.
- No Fish Audio account, API key or license is involved. You subscribe on AWS Marketplace, and IAM
  decides who may call the endpoint: the program that calls it needs `sagemaker:InvokeEndpoint` and
  `sagemaker:InvokeEndpointWithBidirectionalStream` on the endpoint's ARN.
- The endpoint reports each stream's usage, in session hours, to AWS Marketplace for your bill.
  Nothing else of a call leaves your account: the endpoint's logs go to CloudWatch in it.

## Troubleshooting

| What you see | Why | What to do |
| --- | --- | --- |
| `create` stops at once with `ResourceLimitExceeded` | No endpoint quota, or not enough, for the instance type in that region | Ask for `<instance type> for endpoint usage` in Service Quotas: twice your `scale --max` |
| `create` stops after about 30 minutes with `did not start: ... InsufficientInstanceCapacity ...` | AWS had no free machine of that type | `python deploy.py delete`, and once `aws sagemaker wait endpoint-deleted --endpoint-name <endpoint name>` returns, try again later, another instance type, or another region with its own model package ARN |
| `create` stops with `did not start` and another reason | The container did not start | Read its log in CloudWatch, `/aws/sagemaker/Endpoints/<endpoint name>`. An endpoint made without `deploy.py` needs the GPU driver and the two timeouts that [Deploy](#deploy) names |
| Opening a stream fails before any message arrives, with `ModelError` 424 `Failed to establish WebSocket connection` | The instance it reached is at its limit of streams, or stopping | Try again, as the client does; if it goes on, raise `--max` with `scale`, and the quota with it |
| An `error` with `error_type` `invalid_config` says `results.primary_speaker is not supported by this model` | Word timestamps are off: a `config` with `results.primary_speaker`, of any value, is refused | Leave the field out, or deploy with `--word-timestamps`, which a subscription does not take for now |
| An `error` with `error_type` `invalid_config` says `results.diarization_mode is not supported by this model` | This endpoint does not take the field, of any value | Leave it out |
| Some turns come with an `error` of `error_type` `engine_error`, then a `committed` with `degraded: true` | The turn's final pass failed: under load, most often because the GPUs take more streams than they hold | Read the instance's log in CloudWatch; if it comes with your busiest hours, lower `--sessions-per-gpu` with `configure`, with your other settings; with a subscription, keep more instances running (`scale --min`) |
| A stream closes after 30 seconds | No message for 30 seconds | Send `keepalive` while no audio is sent |
| A stream closes during a call with no message | The credentials that signed it expired | Move to a new stream before they expire, as the client does, or open streams with credentials that last longer than your calls |
| `update` or `configure` prints `did not start, still on ...: The provided capacity reservation is in invalid status or has insufficient capacity` | The training plan has no instance free for the new version's | Reserve twice the instances you run, or `delete` and `create` again |
| At 29 minutes, an `error` with `error_type` `max_duration_exceeded`, then the stream ends with `ModelStreamError` | The model's limit for a session (`max_session_ms` in `session_started`; SageMaker ends a stream at 30): the turn being spoken is committed as it is, and audio sent after is not read | Continue on a new stream before then, at a pause, as the client does |

## Billing

You pay per session hour: each stream counts the longer of the time it was open and the audio sent,
in whole seconds, and a stream open without audio counts too. The price is on the product's page on
AWS Marketplace: on its pricing table, one request is one session hour. AWS bills it on your AWS bill,
on top of the instances.
