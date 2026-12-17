# transcribe-stream-2 on Amazon SageMaker

Realtime speech to text from Fish Audio on a SageMaker real-time endpoint in your AWS account,
bought on AWS Marketplace and billed on your AWS bill. The endpoint has no
network: audio and text stay in your account.

| File | What it is |
| --- | --- |
| `deploy.py` | Creates, configures, scales, updates and deletes the endpoint |
| `realtime.mjs` | A sample client: transcribes a recording at the speed it was spoken |
| `transcribe_stream_2_on_sagemaker.ipynb` | The same in Python, from deploying to deleting |
| `sample.wav`, `sample-output.json` | A recording, and the messages the endpoint answers it with (word timestamps on) |

## Deploy

1. Subscribe on AWS Marketplace, then copy the model package ARN of the version and AWS Region you want.
2. Ask for an endpoint quota of the instance type you run (`ml.p5en.48xlarge for endpoint usage`: eight
   H200; also `ml.p5.48xlarge`, eight H100, `ml.p5.4xlarge`, one H100, and `ml.p6-b300.48xlarge`, eight
   B300). Updating an endpoint starts a second set of instances first, so ask for twice the instances
   you run.
3. A role SageMaker can assume, with the `AmazonSageMakerFullAccess` policy.

```bash
pip install boto3
python deploy.py create --model-package <arn> --role <arn>
python deploy.py scale --min 1 --max 4
```

`create` runs the endpoint on `ml.p5en.48xlarge`; `--instance-type` picks another of the four.
`deploy.py` names the GPU driver the container needs (`InferenceAmiVersion`
`al2023-ami-sagemaker-inference-gpu-4-1`), the time an instance may take to download the weights and
start (`ModelDataDownloadTimeoutInSeconds` 1800, `ContainerStartupHealthCheckTimeoutInSeconds`
1200), the routing, and with `scale` the automatic scaling. For calls that must not be cut, add
`--never-scale-in` to `scale`: removing an instance ends the calls on it. `update`, `configure` and
`back` start the new version's instances first and send new calls to them; the calls in progress
end at their next pause, or within 15 seconds with the words so far, and the client connects them
again. Take `deploy.py` from this repository again before `update`: the new version's streams per
GPU come from its table. A version whose instances take fewer streams (the turn detector on, fewer
per GPU) takes back only that many on the instances running: raise `scale --min` first, switch once
`aws sagemaker describe-endpoint --endpoint-name <name>` shows `InService` with the added
instances, then run `scale` again with the `--min` you want.

| Setting | What | Default |
| --- | --- | --- |
| `--turn-detector [GPUS]` | The turn detector model, on GPUs of its own (one, or up to four): turns end sooner | off |
| `--word-timestamps` | Each word's start and end, on a GPU of its own; a client asks for them with `"results": {"ignore_timestamps": false}` in its `config` | off |
| `--sessions-per-gpu <n>` | Streams each GPU that runs the model takes at once, from clients that ask for no drafts | H200 80, H100 48, B300 112 |
| `--turn-detector-sessions <n>` | Streams each of the turn detector's GPUs serves at once | H200 and H100 160, B300 400 |

The turn detector and word timestamps need an 8-GPU instance type. Every other GPU runs the model, and
an instance takes what those GPUs take together; `create` prints that number, and `scale` adds an
instance when the streams on each pass three quarters of it. With the turn detector on, a stream that
starts when its GPUs are full ends its turns as without it; `create` prints how many it serves. Clients that ask for drafts (`"results": {"drafts": true}`) need about half the
`--sessions-per-gpu`.

`configure` gives a running endpoint other settings, and its scaling follows. It takes the whole set,
as `create` does: a setting left out goes back to its default. To halve the streams per GPU of an
H200 endpoint with no other settings, for clients that ask for drafts:

```bash
python deploy.py configure --sessions-per-gpu 40
```

## Transcribe

```bash
npm install
node realtime.mjs <endpoint-name> sample.wav
```

The client calls the endpoint in the region of `AWS_REGION` or of your AWS profile.

Text is written by default, numbers and symbols as written ("$25"); `"results": {"text_format":
"spoken"}` in the `config` gives it as spoken.

The client opens a bidirectional stream (`InvokeEndpointWithBidirectionalStream`) and sends the
messages of the Fish Audio realtime speech-to-text API, MessagePack-encoded: a `config`, then
`audio` once the session has started, then `audio_done`. Copy it into your application: it also

- continues a call longer than 30 minutes, which is how long SageMaker keeps a stream, on a new
  stream at the first pause after 25 minutes;
- connects again when an instance stops or is at its limit of streams.

The program that calls the endpoint needs `sagemaker:InvokeEndpoint` and
`sagemaker:InvokeEndpointWithBidirectionalStream` on the endpoint's ARN.

## Billing

The price is on the product's page on AWS Marketplace. AWS bills it on your AWS bill, on top of the instances.
