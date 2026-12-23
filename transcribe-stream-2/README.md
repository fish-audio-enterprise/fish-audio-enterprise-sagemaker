# transcribe-stream-2 on Amazon SageMaker

Realtime speech to text from Fish Audio on a SageMaker real-time endpoint in your AWS account,
bought on AWS Marketplace and billed on your AWS bill. The endpoint has no network: audio and text
stay in your account.

> [!IMPORTANT]
> A model package from an AWS Marketplace subscription runs the default settings for now: AWS
> refuses settings on it ([step 11](#11-settings-optional--terminal-not-with-a-subscription-yet)).
> Deploy version `transcribe-stream-2-20261222c` or later.

| File | What it is |
| --- | --- |
| `deploy.py` | Plans, creates, configures, scales, updates and deletes the endpoint |
| `realtime.mjs` | A sample client: transcribes a recording at the speed it was spoken |
| `transcribe_stream_2_on_sagemaker.ipynb` | In Python: deploys, transcribes `sample.wav` on one stream and deletes, without the new streams and reconnects of `realtime.mjs` |
| `sample.wav`, `sample-output.json` | A recording, and the messages the endpoint answers it with (word timestamps on, drafts off) |

An AI coding assistant can start from [`AGENTS.md`](../AGENTS.md).

## Steps

The steps come in parts, by when you do them. Each step's title says where you do it:

- **AWS console**: in your browser, signed in to your AWS account. Follow the numbered clicks.
- **Terminal**: in a shell with Python 3.9 or later, the AWS CLI and your AWS credentials, and your
  region set in your AWS configuration.
  Run each grey box that follows **Run**, with your values in place of `<...>` and of the example
  numbers. A grey box that follows **You see** shows what comes back.
- **Your code**: in your application, or your own load test.
- **Read**: nothing to click or run.

Code inside a sentence only names something: you never run it.

| Part | Step | Where |
| --- | --- | --- |
| [1. Get it running](#part-1-get-it-running): required | [1. Choose an instance type](#1-choose-an-instance-type--read) | Read |
| | [2. Ask for the endpoint quota](#2-ask-for-the-endpoint-quota--aws-console) | AWS console |
| | [3. Create an execution role](#3-create-an-execution-role--aws-console) | AWS console |
| | [4. Subscribe and copy the model package ARN](#4-subscribe-and-copy-the-model-package-arn--aws-console) | AWS console |
| | [5. Deploy](#5-deploy--terminal) | Terminal |
| | [6. Check it](#6-check-it--terminal) | Terminal |
| [2. Before production](#part-2-before-production) | [7. Capacity and scaling](#7-capacity-and-scaling--your-code-then-terminal) | Your code, then Terminal |
| | [8. Call it from your application](#8-call-it-from-your-application--your-code) | Your code |
| [3. When you need to](#part-3-when-you-need-to) | [9. Update, roll back and delete](#9-update-roll-back-and-delete--terminal) | Terminal |
| [4. Optional](#part-4-optional) | [10. Reserved instances](#10-reserved-instances-optional--terminal) | Terminal |
| | [11. Settings](#11-settings-optional--terminal-not-with-a-subscription-yet) | Terminal, not with a subscription yet |
| [Reference](#reference) | [12. Billing, data and security](#12-billing-data-and-security--read) | Read |
| | [13. Troubleshooting](#13-troubleshooting--read) | Read |

## Part 1. Get it running

Required: steps 1 to 6 give you a working endpoint.

### 1. Choose an instance type · Read

Each instance type comes with its GPUs, and an instance uses all of them: the image finds them when
it starts and splits them between the model and the turn detector by itself. You choose only the
instance type, in step 5.

| Instance type | GPUs | Streams at once an instance takes | For |
| --- | --- | --- | --- |
| `ml.p5en.48xlarge` (the default) | 8 × H200 | 540 | Production |
| `ml.p5e.48xlarge` | 8 × H200 | 540 | Production |
| `ml.p5.48xlarge` | 8 × H100 | 300 | Production |
| `ml.p6-b300.48xlarge` | 8 × B300 | 1200 | Production |
| `ml.p5.4xlarge` | 1 × H100 | 75 | Trying it out: no turn detector, no word timestamps |

A stream is one call's audio in one channel: a call whose two sides you transcribe separately takes
two. Past this number an instance refuses new streams. How many it serves well for your calls, and
how many instances you need: [step 7](#7-capacity-and-scaling--your-code-then-terminal).

### 2. Ask for the endpoint quota · AWS console

Do this first: a request can take a while.

1. Open Service Quotas in the region you will deploy in.
2. Choose **AWS services**, then **Amazon SageMaker**.
3. Search by quota name for `<instance type> for endpoint usage`, for example
   `ml.p5en.48xlarge for endpoint usage`, and select it. It starts at 0.
4. Choose **Request increase at account level**. For a first trial, ask for 2: one instance, and room
   for an update, which starts the new instances before it stops the old ones. For production, ask
   for twice the most instances you will run
   ([step 7.2](#72-work-out-how-many-instances-you-need--read)).
5. Wait for the request to be approved before step 5.

### 3. Create an execution role · AWS console

Skip this if you have one.

1. In IAM, choose **Roles**, then **Create role**.
2. Choose **AWS service**, the service **SageMaker** and the use case **SageMaker - Execution**: it
   gives the role the `AmazonSageMakerFullAccess` policy.
3. Name the role, and choose **Create role**.
4. Copy the role's ARN: step 5 needs it.

### 4. Subscribe and copy the model package ARN · AWS console

1. Open the [product's page on AWS Marketplace](https://aws.amazon.com/marketplace/pp/prodview-csp5yfeg7l7my),
   or the private offer we sent you, and subscribe. It needs no approval from us.
2. In AWS Marketplace, open **Manage subscriptions**, and choose **Configure** on the product's row.
3. Under **Service**, choose **AWS command line interface (CLI)**. Under **Version**, choose
   `transcribe-stream-2-20261222c` or later.
4. Under **Model ARNs**, copy the one for your region: step 5 needs it.

If the product's page does not open for your AWS account, send the account's 12-digit ID to
support@fish.audio. Subscribing takes an AWS identity allowed to subscribe, such as one with the
`AWSMarketplaceManageSubscriptions` policy.

### 5. Deploy · Terminal

About 15 minutes. Your AWS credentials need the `AmazonSageMakerFullAccess` policy: it covers what
`deploy.py` does. With instances reserved in a training plan, use the `create` line of
[step 10](#10-reserved-instances-optional--terminal) instead. Run, with the ARNs from steps 3 and 4
and the instance type from step 1:

```bash
git clone https://github.com/fish-audio-enterprise/fish-audio-enterprise-sagemaker
cd fish-audio-enterprise-sagemaker/transcribe-stream-2
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade "boto3[crt]"
python deploy.py create --model-package <model package ARN> --role <role ARN> \
  --instance-type ml.p5en.48xlarge
```

It prints what an instance takes, deploys, and returns once the endpoint is in service. The later
steps run in this folder, with `.venv` active: in a new shell, go back to this folder and activate
`.venv` again, as in the box above. boto3 needs its `crt` extra to use credentials from `aws login`.

You can add to the `create` line:

| Add | Default | For |
| --- | --- | --- |
| `--name <name>` or `--region <region>`, before `create` | `transcribe-stream-2`, the region of `AWS_REGION` or of your AWS configuration | Another name or region. Give it, before the command, to every later `deploy.py` command; `realtime.mjs` takes the name as its first argument |
| `--reservation <plan ARN>` | | Reserved instances: [step 10](#10-reserved-instances-optional--terminal) |

<details>
<summary>What <code>deploy.py</code> sets for you</summary>

| Setting | Value | Why |
| --- | --- | --- |
| `InferenceAmiVersion` | `al2023-ami-sagemaker-inference-gpu-4-1` | The GPU driver the container needs |
| `ModelDataDownloadTimeoutInSeconds` | 1800 | Time to download the weights |
| `ContainerStartupHealthCheckTimeoutInSeconds` | 1200 | Time to start |
| `RoutingStrategy` | `LEAST_OUTSTANDING_REQUESTS` | Each new stream goes to the instance with the fewest |

An endpoint made without `deploy.py` needs the first three.

</details>

### 6. Check it · Terminal

The client calls `runtime.sagemaker.<region>.amazonaws.com` on port 8443, not 443: let it through
your firewall and proxy. It uses the region of `AWS_REGION` or of your AWS profile. Run, with Node.js
20 or later, in the same folder, and your endpoint's name if you gave `--name`:

```bash
npm install
node realtime.mjs transcribe-stream-2 sample.wav
```

You see each turn's text as it is committed, then one line with the whole text and the seconds of
audio sent:

```text
<|speaker:0|>Hello, thank you for calling. I'd like to check on my order, please. It was placed last Tuesday and it still says processing.
{"text":"<|speaker:0|>Hello, thank you for calling. I'd like to check on my order, please. It was placed last Tuesday and it still says processing.","audio_s":6.7338125}
```

`<|speaker:0|>` marks who speaks: Speakers in the WebSocket reference (step 8) explains the tags.
Each instance's log is in CloudWatch, in the log group
`/aws/sagemaker/Endpoints/<endpoint name>`: when it starts, it names the GPUs and the streams the
instance takes at once.

The endpoint is billed for every hour it runs, streams or not: when you are done trying it, delete
it ([step 9](#9-update-roll-back-and-delete--terminal)).

## Part 2. Before production

Skip this part for a first trial.

### 7. Capacity and scaling · Your code, then Terminal

Until you turn on scaling, the endpoint runs one instance, and streams past what it takes are
refused. Find what one instance serves for your calls, work out how many instances you need, then
turn on scaling.

#### 7.1 Measure what one instance serves · Your code

An instance takes at most the streams in step 1, 540 on `ml.p5en.48xlarge`. How many it serves well
depends on your calls: how much people talk, and what your clients ask for. Measure it before you
turn on scaling, while all the streams go to the one instance. With your own load test and
recordings like your calls, add streams until the time from the end of a turn's speech to its
`committed` is longer than you accept, or turns start to fail: an `error` of `error_type`
`engine_error`, then a `committed` with `degraded: true`. The most streams that pass both checks are
what one instance serves for you; if you reach the number in step 1, use that number. Copies
of `realtime.mjs` can make the load, as they send recordings at the speed they were spoken, but they
print no timings, and a failed turn as `error 500`, `503` or `504`.

Before you test, the number in step 1 is only a first estimate; support@fish.audio can give a better
one for your calls. Measure before you size for production.

#### 7.2 Work out how many instances you need · Read

| | How | Example: one instance serves 480; 1,500 streams at peak, 600 at the usual peak |
| --- | --- | --- |
| When to add an instance (`--add-at` in 7.3) | What one instance serves, minus the most your streams at once can rise in about 10 minutes, the time an added instance takes to start. At least 1, and below the number in step 1. Lower leaves more room to spare | Streams at once rise by up to 120 in 10 minutes: 480 − 120 = **360** |
| The most instances | Your peak streams ÷ that number, rounded up | 1500 ÷ 360 = 4.2: **5** |
| The fewest | Your usual peak streams ÷ that number, rounded up | 600 ÷ 360 = 1.7: **2** |
| Quota (step 2), or instances reserved | Twice the most: an update starts the new instances before it stops the old ones | **10** |

If your streams can rise by as much as one instance serves within 10 minutes, the first row gives 0
or less. Then keep the instances for your peak running: your peak streams ÷ what one instance serves,
rounded up, as both the fewest and the most, and leave `--add-at` out.

#### 7.3 Turn on scaling · Terminal

If your quota is below 7.2's, ask for more first (step 2). Run one of the two commands below. Removing
an instance ends the calls on it: for calls that must not be cut, run the second. Run, with your
numbers from 7.2:

```bash
python deploy.py scale --min 2 --max 5 --add-at 360
```

You see:

```text
transcribe-stream-2: 2 to 5 instances, added past 360 streams on each, removed as they shrink
```

- `--min`: instances that always run, and are billed while idle too.
- `--max`: never more instances than this; streams past what they take are refused.
- `--add-at`: once the streams per instance pass it on average, instances are added, up to `--max`,
  to bring the average back under it; the added instances take new streams. It must be below what an instance
  takes: the number in step 1, or what `plan` prints for your settings. Without it, three quarters of
  that number: 405 on `ml.p5en.48xlarge`. It is not a setting of step 11, so a subscription takes it.
  `update`, `configure` and `back` keep it, unless an instance of the new version takes no more than
  it: then it goes back to the default, and `deploy.py` says so.
- When the streams stay low long enough that fewer instances can take them, instances are removed,
  at most once every 10 minutes.
- Each `scale` replaces the one before: give it every option you want to keep.

For calls that must not be cut, run this instead, every time:

```bash
python deploy.py scale --min 2 --max 5 --add-at 360 --never-scale-in
```

Instances added at a peak then stay, and are billed, until you run `scale` again without
`--never-scale-in`. Lowering `--max` below the instances running still removes instances, and ends
their calls. `--never-scale-in` keeps no stream past an update (step 9) or past 29 minutes: the
client goes on with the call on a new stream.

### 8. Call it from your application · Your code

Start from `realtime.mjs`, or the notebook in Python. The messages are those of the Fish Audio
realtime speech-to-text API: the
[WebSocket reference](https://docs.fish.audio/api-reference/endpoint/websocket/asr-realtime) has
every message and option. On this endpoint:

| | |
| --- | --- |
| Connection | `InvokeEndpointWithBidirectionalStream` to `runtime.sagemaker.<region>.amazonaws.com` on port 8443, not 443: let it through your firewalls and proxies. Open the streams from your backend, in the endpoint's region: from another continent the network adds hundreds of milliseconds. Your end users never call the endpoint |
| Private network | From a VPC without internet access, call through an interface VPC endpoint for `com.amazonaws.<region>.sagemaker.runtime`, with private DNS on and port 8443 open to your servers in its security group. Create it in every Availability Zone your servers run in. In our tests, the default hostname resolved to the endpoint in the server's own zone, and each zone took about 125 streams at once, even with two endpoints in it: spread the streams over zones, with servers in each zone or by opening them to the endpoint's zonal DNS names in turn |
| Access | IAM: `sagemaker:InvokeEndpoint` on the endpoint's ARN. No API key, no model header |
| Audio | 16-bit PCM in one channel, at 8000 to 48000 Hz (the reference lists the rates). Decode phone audio in μ-law or A-law to 16-bit PCM, and send it at 8000 Hz |
| Messages | MessagePack-encoded: a `config`, then `audio` once the session has started, then `audio_done` |
| Languages | The model detects the language itself. When you know a call's language, give it in the `config` as `"language_hints": ["<code>"]`, a code from the [WebSocket reference](https://docs.fish.audio/api-reference/endpoint/websocket/asr-realtime#language-hints). Urdu needs it: without it, Urdu is written in Hindi's Devanagari script |
| Idle | A stream with no message for 30 seconds is closed: send `keepalive` while no audio is sent |
| Length | A session ends at 29 minutes and a stream at 30. A stream also ends at once, with no message, when the credentials that signed it expire |

Text is written by default, numbers and symbols as written ("$25"); `"results": {"text_format":
"spoken"}` in the `config` gives it as spoken. Drafts come by default: the text of a turn while it is
spoken, and each turn committed sooner. On a subscription, leave `results.primary_speaker` out of a
`config`: it needs word timestamps (step 11).

`realtime.mjs` already does what follows. The notebook opens one stream and does none of it: in
Python, add it yourself.

- continues a long call on a new stream, at the first pause after 25 minutes or at 28 minutes
  whatever is being said;
- does the same before the credentials it signed the stream with expire, at the first pause once
  they have less than 4 minutes left or at 1 minute: temporary credentials (a role, SSO,
  `aws login`) last from 15 minutes to a few hours;
- connects again when SageMaker refuses a stream, an instance stops or is at its limit of streams, or
  a stream is lost, and then sends the audio since the last committed turn again, its last 90
  seconds at most;
- stops when the endpoint refuses its `config` (an `error` with `code` 400): another stream would be
  refused too.

Either way the new stream is a new session: times (`*_ms`), turn and speaker numbers start over, and
what you sent with `context_add` and `configure`, and the current `agent_speaking`, must be sent
again.

## Part 3. When you need to

### 9. Update, roll back and delete · Terminal

Run the one you need.

`update` moves to another version with the same settings, `back` to the version before, and
`configure` (step 11) to other settings. Each starts the new instances, in about 15 minutes, and
sends new streams to them. Streams in progress end at their next pause, or within 15 seconds with the
words so far, and the client connects them again. If the new version does not start, the endpoint
stays on the version it was on.

**Before `update`, `back` or `configure`:**

1. See what an instance will take after it. For `back`, it is what an instance of the version the
   running one replaced takes: the number `create`, `update` or `configure` printed for it. For `update` or
   `configure`, take the new `deploy.py`, and give `plan` the
   settings the endpoint will have. Run:

   ```bash
   git pull
   python deploy.py plan --instance-type <your instance type>
   ```

2. If that is fewer streams than an instance takes now, the same instances cannot take back every
   call: raise the fewest instances, and the most if it is lower, and lower `--add-at` below the new
   number (step 7.3). Then run
   this until it prints `InService` and at least the new fewest:

   ```bash
   aws sagemaker describe-endpoint --endpoint-name <endpoint name> --region <region> \
     --query '[EndpointStatus, ProductionVariants[0].CurrentInstanceCount]' --output text
   ```

3. Check that your quota holds twice the instances then running.

**To move to another version**, copy its model package ARN as in step 4, and run:

```bash
python deploy.py update --model-package <new model package ARN> --role <role ARN>
```

**To go back** to the version before, run:

```bash
python deploy.py back
```

Afterwards, if you raised the fewest instances, run your `scale` line of 7.3 again with the fewest
you want. If you turned on scaling and one of the three is cut off before it returns, run your
`scale` line again once the endpoint is in service.

**To delete the endpoint**, which is what costs money: stop your clients first, as streams in
progress go on until they end, and are billed. Run:

```bash
python deploy.py delete
```

Its versions, each a model and an endpoint configuration, are free and stay. To create an endpoint of
the same name again, first run this until it returns:

```bash
aws sagemaker wait endpoint-deleted --endpoint-name <endpoint name> --region <region>
```

## Part 4. Optional

### 10. Reserved instances (optional) · Terminal

Only with a SageMaker training plan for endpoints. Instead of the `create` line of step 5, once the
plan is active, run:

```bash
python deploy.py create --model-package <model package ARN> --role <role ARN> \
  --reservation <plan ARN> --instance-type <plan instance type>
```

- The endpoint runs on the plan's instances and no others; `update` and `configure` keep the plan.
- Keep `--max` (step 7.3) within the instances the plan holds.
- Reserve twice the instances you run if you will update or change settings: they start the new
  version's instances first, and with no instance free in the plan they fail and leave the endpoint
  on the version it was on.
- An endpoint you delete holds the plan's instances for about 10 more minutes. To see whether the
  plan is active and how many of its instances are free, run, with the end of the plan ARN (after
  `training-plan/`) as `<plan name>`:

  ```bash
  aws sagemaker describe-training-plan --training-plan-name <plan name> --region <region> \
    --query '[Status, AvailableInstanceCount]' --output text
  ```

- AWS starts stopping the plan's instances 30 minutes before each reserved block ends, and the
  endpoint stops serving.

### 11. Settings (optional) · Terminal, not with a subscription yet

A subscription takes none for now. `deploy.py` gives the settings to the container as environment
variables of the SageMaker model, and AWS refuses environment variables on a model package from an
AWS Marketplace subscription: if you give settings other than the defaults, `deploy.py` stops with a
message, and nothing is created or changed. Give settings to `create`: changing them later starts new
instances.

| Setting | What | Default |
| --- | --- | --- |
| `--turn-detector [GPUS]` | The turn detector model, on GPUs of its own: as many as serve every stream, or the number given (1 to 4). Turns end sooner, with `eager_end_of_turn`, `user_backchannel` and non-user turns (`user_turn: false`) | On, on an 8-GPU instance type |
| `--no-turn-detector` | No turn detector: the model on every GPU that word timestamps leave, so an instance takes about twice the streams, and turns end on the CPU about a second later, with none of the above | |
| `--word-timestamps` | Each word's start and end, and `results.primary_speaker`, on a GPU of its own; a client asks for timestamps with `"results": {"ignore_timestamps": false}` in its `config` | Off |
| `--sessions-per-gpu <n>` | Streams each GPU that runs the model takes | H200 135, H100 75, B300 300 |
| `--turn-detector-sessions <n>` | Streams each turn detector GPU serves: what its memory holds, so a higher number serves no more | H200 200, H100 90, B300 400 |

What an instance takes with them:

| Instance type | Default | `--word-timestamps` | `--no-turn-detector` |
| --- | --- | --- | --- |
| `ml.p5en.48xlarge`, `ml.p5e.48xlarge`, 8 H200 | 540, the turn detector on 4 GPUs | 540, the turn detector on 3 | 1080 |
| `ml.p5.48xlarge`, 8 H100 | 300, on 4 | 300, on 3: 270 with the turn detector | 600 |
| `ml.p6-b300.48xlarge`, 8 B300 | 1200, on 4 | 1200, on 3 | 2400 |
| `ml.p5.4xlarge`, 1 H100 | 75, no turn detector | Needs 8 GPUs | 75 |

To see what an instance takes with a setting, without deploying anything, run:

```bash
python deploy.py plan --word-timestamps
```

To give a running endpoint other settings, give the whole set: a setting left out goes back to its
default. For example, on H200 with the turn detector on 4 GPUs, after 7.1 showed an instance serves
500 streams well (500 ÷ 4 = 125 per GPU), run:

```bash
python deploy.py configure --sessions-per-gpu 125
```

- By default, the turn detector gets as many GPUs as serve every stream the model's GPUs take, but
  never more than run the model. A stream that starts while they serve all they can has no turn detector for
  its whole session. Its turns then end on the CPU, about a second later, with no
  `eager_end_of_turn`. Every turn counts as the caller's, a backchannel or a TV in the background
  too, and nothing tells the client. `python deploy.py plan --turn-detector 3` prints 675 on
  `ml.p5en.48xlarge`, 600 with the turn detector.
- Without the turn detector, a voice-activity model alone starts each turn, and it can miss whole
  turns of some robotic, formant-synthesis voices; natural speech is fine.
- The streams per GPU are one default for every use, under the lowest case we measured: what a GPU
  carries depends on the turn detector, drafts and how much of the time speakers talk (fewer when
  they talk more). To set `--sessions-per-gpu`, divide what 7.1 measured by the GPUs that ran the
  model (`plan` prints how many), and round down; then check with `plan` that the split stays the
  same. To test more than an instance takes, raise it first.
- `update` keeps the turn detector's GPUs. If `plan` with your settings shows another split for the
  new version, `configure` with those settings moves to it.

## Reference

### 12. Billing, data and security · Read

- You pay per session hour: each stream counts the longer of the time it was open and the audio
  sent, in whole seconds, and a stream open without audio counts too. The price is on the product's
  page on AWS Marketplace: on its pricing table, one request is one session hour. AWS bills it on
  your AWS bill, on top of the instances.
- The model runs with network isolation: its container has no network.
- No Fish Audio account, API key or license is involved. You subscribe on AWS Marketplace, and IAM
  decides who may call the endpoint (step 8).
- The endpoint reports each stream's usage, in session hours, to AWS Marketplace for your bill.
  Nothing else of a call leaves your account: the endpoint's logs go to CloudWatch in it.

### 13. Troubleshooting · Read

Start with the instance's log in CloudWatch, in the log group
`/aws/sagemaker/Endpoints/<endpoint name>`.

#### When you create, update or configure

| What you see | Why | What to do |
| --- | --- | --- |
| `create` stops at once with `ResourceLimitExceeded` | No endpoint quota, or not enough, for the instance type in that region | Ask for it: step 2 |
| `create` stops after about 30 minutes with `did not start: ... InsufficientInstanceCapacity ...` | AWS had no free machine of that type | Delete the endpoint and wait until it is gone (step 9). Then try again later, another instance type, or another region with its own model package ARN |
| `create`, `update` or `configure` stops with `... The provided capacity reservation is in invalid status or has insufficient capacity` | The training plan is not active, or has too few instances free: an endpoint you delete holds its instances for about 10 more minutes | A failed `create` leaves its endpoint: delete it (step 9). `update` and `configure` need twice the instances you run (step 10): without them, `delete` and `create` again. Before `create`, check the plan as step 10 shows |
| `create` stops with `did not start` and another reason | The container did not start | Read its log. An endpoint made without `deploy.py` needs the GPU driver and the two timeouts of step 5 |

#### When a stream opens

| What you see | Why | What to do |
| --- | --- | --- |
| Opening a stream fails before any message arrives, with `ModelError` 424 `Failed to establish WebSocket connection` | The instance it reached is at its limit of streams, or stopping | Try again, as the client does; if it goes on, raise `--max` (step 7.3), and the quota with it |
| Opening a stream fails before any message arrives, with `ThrottlingException` | SageMaker refuses some streams when many open at once. Through a VPC endpoint, in our tests, it refused every new one while about 125 were open in the zone the server reached | Try again a second or two later, as the client does. If it goes on through a VPC endpoint, spread the streams over its zones (step 8) |
| Opening a stream fails after about 15 seconds with `HTTP/2 stream is abnormally aborted in mid-communication with result code 2`, and the client gives up after about 2 minutes | Port 8443 is blocked on the way: a firewall, a proxy, or the security group of a VPC endpoint. We also saw it when many streams were retried at once through a VPC endpoint | Let 8443 through to `runtime.sagemaker.<region>.amazonaws.com` (step 6). If it is open, open fewer streams at once |
| An `error` with `error_type` `invalid_config` says `results.primary_speaker is not supported by this model` | Word timestamps are off: a `config` with `results.primary_speaker`, of any value, is refused | Leave the field out, or deploy with `--word-timestamps` (step 11), which a subscription does not take for now |
| An `error` with `error_type` `invalid_config` says `results.diarization_mode is not supported by this model` | This endpoint does not take the field, of any value | Leave it out |

#### During a call

| What you see | Why | What to do |
| --- | --- | --- |
| Some turns come with an `error` of `error_type` `engine_error`, then a `committed` with `degraded: true` | The turn's final pass failed: under load, most often because the instances take more streams than they serve well | Read the instance's log. If it comes with your busiest hours, lower `--add-at` or raise `--min` (step 7.3), or open fewer streams at once; with settings, you can also lower `--sessions-per-gpu` (step 11) |
| A stream closes after 30 seconds | No message for 30 seconds | Send `keepalive` while no audio is sent |
| A stream closes during a call with no message | The credentials that signed it expired | Move to a new stream before they expire, as the client does, or open streams with credentials that last longer than your calls |
| At 29 minutes, an `error` with `error_type` `max_duration_exceeded`, then the stream ends with `ModelStreamError` | The model's limit for a session (`max_session_ms` in `session_started`; SageMaker ends a stream at 30): the turn being spoken is committed as it is, and audio sent after is not read | Continue on a new stream before then, at a pause, as the client does |
