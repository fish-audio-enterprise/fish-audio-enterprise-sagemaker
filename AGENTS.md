# AGENTS.md

This repository shows how to run Fish Audio's models, bought on AWS Marketplace, on Amazon SageMaker
in the customer's own AWS account. If you are an AI assistant helping someone deploy or call one,
read this, then the model's README.

## transcribe-stream-2: realtime speech to text

The guide is [`transcribe-stream-2/README.md`](transcribe-stream-2/README.md); run the commands in
`transcribe-stream-2/`. The order:

1. Check the endpoint quota first (`<instance type> for endpoint usage` in Service Quotas, in the
   person's region; it starts at 0): ask for 2 for a trial, or twice the most instances they will run
   (their `scale --max`). A request can take a while.
2. A role SageMaker can assume, with `AmazonSageMakerFullAccess`. The credentials that run
   `deploy.py` need that policy too.
3. The person subscribes on AWS Marketplace and copies the model package ARN of the version, in their
   region: each region has its own. Leave the subscription to them.
4. Check the settings the person wants (the README's Settings) with `python deploy.py plan
   [settings]`. A model package from an AWS Marketplace subscription takes no settings for now: for
   one, plan and create with the instance type alone (version `transcribe-stream-2-20261222c` or
   later), tell the person it runs the defaults, and where the README would change a setting, plan
   on the defaults: a lower `scale --add-at`, more instances with `scale --min`, or fewer streams at
   once. `plan` prints what an instance takes and deploys nothing, while `create` deploys right after
   it prints. Then deploy with
   `python deploy.py create --model-package <arn> --role <arn> [settings]` (changing settings later
   starts new instances), not with SageMaker calls of your own:
   `deploy.py` sets the GPU driver (`InferenceAmiVersion`), the start-up timeouts and the routing the
   container needs. It returns when the endpoint is in service, about 15 minutes later; `update`,
   `configure` and `back` wait as long and then point the scaling at the new version. If your shell
   has a time limit, run these four in the background; if `update`, `configure` or `back` is cut off
   on an endpoint with scaling on, run `scale` again once the endpoint is in service.
5. Check it, with Node.js 20 or later: `npm install`, then `node realtime.mjs <endpoint name> sample.wav`.
6. Before production, scale it: `python deploy.py scale --min <n> --max <n> [--add-at <n>]`. The
   README's Capacity and scaling says how to pick the three from the person's load test.

To call the endpoint from an application, start from `realtime.mjs` (Node.js) or the notebook
(Python). Easy to get wrong:

- The messages are those of the Fish Audio realtime speech-to-text API, MessagePack-encoded, over
  `InvokeEndpointWithBidirectionalStream`, which goes to `runtime.sagemaker.<region>.amazonaws.com`
  on port 8443. The
  [WebSocket reference](https://docs.fish.audio/api-reference/endpoint/websocket/asr-realtime) has
  every message and option; here there is no API key and no model header.
- SageMaker refuses some streams with `ThrottlingException` when many open at once: try them again a
  second or two later, as `realtime.mjs` does. Create a VPC interface endpoint in every Availability
  Zone the servers run in: in our tests, the default hostname resolved to the endpoint in the
  server's own zone, and each zone took about 125 streams at once, so spread the streams over zones
  (README, step 8).
- In Python, open the stream with `aws-sdk-sagemaker-runtime-http2` (Python 3.12 or later), as the
  notebook does, and add the new streams and reconnects of `realtime.mjs`: the notebook has neither.
- Send `keepalive` while no audio is sent: a stream that carries no message for 30 seconds is closed.
  The model ends a session at 29 minutes, and SageMaker a stream at 30: continue on a new stream
  before then, as `realtime.mjs` does. AWS also ends a stream at once, with no message, when the
  credentials that signed it expire: temporary ones (a role, SSO, `aws login`) last from 15 minutes
  to a few hours, so move to a new stream at a pause before they do, as `realtime.mjs` does, and
  after a lost stream send the audio since the last committed turn again (its last 90 seconds at
  most: a turn lasts 60 at most). That new stream, like one after a reconnect, is a new session:
  times, turn and speaker numbers start over, and what was sent with `context_add` and `configure`,
  and the current `agent_speaking`, must be sent again.
- Drafts come by default: a client needs no setting for them.
- `eager_end_of_turn`, `user_backchannel` and non-user turns (`user_turn: false`) need the turn
  detector, on by default on an 8-GPU instance type (`--no-turn-detector` leaves it off, for about
  twice the streams an instance); word timestamps and `results.primary_speaker` need
  `--word-timestamps`. Both need an 8-GPU instance type: `ml.p5.4xlarge` has neither. Without word timestamps, a `config` with
  `results.primary_speaker`, of any value, is refused; a `config` with `results.diarization_mode` is
  refused on every endpoint.
- Capacity, for a subscription too: the person load-tests traffic like their clients' (README,
  Capacity) to find what an instance serves well for their use, and sets `scale --add-at` below it,
  as the README's 7.2 works out. When their streams can rise by a whole instance's within 10
  minutes, 7.2 keeps the peak's instances running instead, with no `--add-at`.
  `engine_error` followed by a `committed` with `degraded: true` is a turn whose final pass failed:
  read the instance's log in CloudWatch first, and when the failures come with the busiest hours,
  lower `scale --add-at` or raise `scale --min`.
- The next three items change settings: none of them applies to an AWS Marketplace subscription for
  now (step 4).
- By default, or with `--turn-detector` without a number, the turn detector gets as many GPUs as serve every stream, but
  never more than run the model: at the default streams per GPU half of an 8-GPU instance type, 3
  with word timestamps, where on `ml.p5.48xlarge` some streams then go without it (`plan` says how
  many).
  A stream past what the turn detector serves has none for its whole session: its turns end, on the
  CPU, about a second later, with no `eager_end_of_turn`, and every turn is the caller's, a
  backchannel or a TV in the background too. A smaller number takes more streams an instance, and
  not every one of them gets the turn detector: ask the person which they want (`plan` prints both,
  with their other settings).
- The default streams per GPU are one figure for every use, under the lowest case measured: a GPU
  carries more or fewer with the turn detector, drafts and how much of the time speakers talk (fewer
  when they talk more). `--sessions-per-gpu` is the load test's total divided by the GPUs that ran
  the model in it (`plan` prints how many), rounded down; lower it when degraded turns come with the
  busiest hours. Leave `--turn-detector-sessions` at its default, what the turn detector's memory
  holds: a higher number serves no more, and `plan` then counts streams it does not serve.
- `update` keeps the turn detector's GPUs. With the turn detector on, run `plan` with the person's
  settings and `--instance-type` afterwards: if the split it shows differs from what `update`
  printed, ask the person, and `configure` with those settings moves to it (if it takes fewer
  streams an instance, first do what the README's step 9 says). A number of GPUs the person chose is
  theirs to keep.
- `configure` replaces the whole set of settings, and `scale` its `--add-at` and `--never-scale-in`:
  repeat every one to keep.
- A SageMaker training plan the person bought, of an instance type `deploy.py` takes, goes on the
  endpoint only at `create`: `--reservation <plan ARN> --instance-type <the plan's>`, once the plan
  is active. `update` and `configure` keep it, and start the new version's instances before the old
  ones stop: with no instance free in the plan they fail and the endpoint stays on its version.
- `deploy.py delete` does not cut calls in progress: they go on until they end, and are billed. Stop
  the person's clients first.
- A stream that fails to open before any message arrives (`ModelError` 424 `Failed to establish
  WebSocket connection`) reached an instance at its limit of streams, or one that is stopping: try again, and if it goes on, raise `--max` with
  `deploy.py scale`, and the quota with it.

When something fails, the README's Troubleshooting says what to do.
