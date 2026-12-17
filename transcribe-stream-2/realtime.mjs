// Transcribe a call with a transcribe-stream-2 endpoint while it is spoken.
//
//   npm install
//   node realtime.mjs <endpoint-name> <recording.wav>
//
// The recording, 16-bit PCM in one channel, is sent at the speed it was spoken, as a phone call or
// a microphone would send it. Each message is one of the Fish Audio realtime speech-to-text API,
// MessagePack-encoded in a binary part. Prints each turn's text when it is committed, then one JSON
// line with the whole text and the seconds of audio sent.

import { readFile } from "node:fs/promises";
import { setTimeout as sleep } from "node:timers/promises";
import {
  InvokeEndpointWithBidirectionalStreamCommand,
  SageMakerRuntimeHTTP2Client,
} from "@aws-sdk/client-sagemaker-runtime-http2";
import { decode, encode } from "@msgpack/msgpack";

// SageMaker ends a stream after 30 minutes, and the model a session after 29. A call goes on on a
// new stream at the first pause after RENEW_AFTER_MS, or at RENEW_BY_MS whatever is being said.
const RENEW_AFTER_MS = 25 * 60 * 1000;
const RENEW_BY_MS = 28 * 60 * 1000;
// A stream an instance refuses (at its limit of streams, or stopping) is tried again after these.
const RETRY_AFTER_MS = [1000, 2000, 4000, 8000, 16000];
const CHUNK_MS = 100;

/** What goes to the endpoint: an async iterable that messages can be added to. */
class Outbox {
  #waiting = [];
  #wake = () => {};
  #closed = false;

  send(message) {
    this.#waiting.push({ PayloadPart: { Bytes: encode(message), DataType: "BINARY" } });
    this.#wake();
  }

  close() {
    this.#closed = true;
    this.#wake();
  }

  async *[Symbol.asyncIterator]() {
    while (true) {
      while (this.#waiting.length) yield this.#waiting.shift();
      if (this.#closed) return;
      await new Promise((resolve) => (this.#wake = resolve));
    }
  }
}

/** One stream. Audio waits until the endpoint has started the session, and so does its end. */
class Stream {
  outbox = new Outbox();
  texts = [];
  ready; // settles at session_started, or with the stream's failure before it
  done; // settles after session_done, or with the stream's failure
  #queued = [];
  #started = false;
  #finishing = false;

  constructor(client, endpoint, config, onMessage) {
    let started, failed;
    this.ready = new Promise((resolve, reject) => ((started = resolve), (failed = reject)));
    this.ready.catch(() => {});
    this.outbox.send(config);
    const command = new InvokeEndpointWithBidirectionalStreamCommand({ EndpointName: endpoint, Body: this.outbox });
    this.done = client.send(command).then(async (answer) => {
      let over = false;
      try {
        for await (const event of answer.Body) {
          if (!event.PayloadPart?.Bytes) throw new Error(JSON.stringify(event));
          const message = decode(event.PayloadPart.Bytes);
          if (message.type === "session_started") {
            this.#start();
            started();
          } else if (message.type === "committed" && message.text) {
            this.texts.push(message.text);
          } else if (message.type === "session_done") {
            over = true;
            this.outbox.close(); // not before: closing the input ends the whole stream
          }
          onMessage(message);
        }
      } catch (error) {
        if (!over) throw error; // after session_done, SageMaker reports the model's close as an error
      }
      if (!over) throw new Error("the stream ended before session_done");
    });
    this.done.catch((error) => {
      this.outbox.close();
      failed(error);
    });
  }

  audio(pcm) {
    if (this.#started) this.outbox.send({ type: "audio", data: pcm });
    else this.#queued.push(pcm);
  }

  finish() {
    if (this.#started) this.#end();
    else this.#finishing = true;
  }

  /** The audio a stream that failed before it started never sent. */
  takeQueued() {
    return this.#queued.splice(0);
  }

  #start() {
    this.#started = true;
    for (const pcm of this.#queued.splice(0)) this.outbox.send({ type: "audio", data: pcm });
    if (this.#finishing) this.#end();
  }

  #end() {
    this.outbox.send({ type: "audio_done" });
  }
}

/** A call: its audio goes to one stream after another, each stream's text kept in that order. */
class Call {
  #client = new SageMakerRuntimeHTTP2Client({});
  #streams = [];
  #current = null; // the stream audio goes to; none while connecting again
  #pending = []; // audio while no stream takes it
  #connecting = Promise.resolve();
  #openedAt = 0;
  #speaking = false; // on the current stream, since speech_start and until the turn is committed
  #failed = null; // why connecting again failed

  constructor(endpoint, sampleRate) {
    this.endpoint = endpoint;
    this.config = { type: "config", audio: { format: "pcm_s16le", sample_rate: sampleRate, channels: 1 } };
  }

  get text() {
    return this.#streams.flatMap((stream) => stream.texts).join(" ");
  }

  async start() {
    this.#connecting = this.#connect();
    await this.#connecting;
  }

  audio(pcm) {
    if (this.#failed) throw this.#failed;
    if (!this.#current) return void this.#pending.push(pcm);
    const age = Date.now() - this.#openedAt;
    if (age > RENEW_BY_MS || (age > RENEW_AFTER_MS && !this.#speaking)) this.#renew();
    this.#current.audio(pcm);
  }

  /** Finishes the last stream, on a new one if it is lost, and waits for every stream's text. */
  async end() {
    try {
      for (;;) {
        await this.#connecting;
        const stream = this.#current;
        stream.finish();
        const finished = await stream.done.then(
          () => true,
          () => false,
        );
        if (finished || this.#current === stream) break;
      }
      await Promise.allSettled(this.#streams.map((stream) => stream.done));
    } finally {
      this.#client.destroy();
    }
  }

  async #connect() {
    for (const wait of [0, ...RETRY_AFTER_MS]) {
      await sleep(wait);
      const stream = this.#open();
      try {
        await stream.ready;
      } catch (error) {
        console.error(`stream refused: ${error.message}`);
        continue;
      }
      this.#use(stream);
      for (const pcm of this.#pending.splice(0)) stream.audio(pcm);
      return;
    }
    throw new Error("no instance took the stream");
  }

  #open() {
    const stream = new Stream(this.#client, this.endpoint, this.config, (message) => this.#heard(stream, message));
    stream.done.catch((error) => this.#lost(stream, error));
    return stream;
  }

  #use(stream) {
    this.#streams.push(stream);
    this.#current = stream;
    this.#openedAt = Date.now();
    this.#speaking = false;
  }

  /** Moves the call to a new stream at a pause; the old one finishes the audio it has. */
  #renew() {
    const old = this.#current;
    this.#use(this.#open());
    old.finish();
  }

  #lost(stream, error) {
    if (stream !== this.#current) return;
    console.error(`stream lost: ${error.message}; connecting again`);
    this.#pending.unshift(...stream.takeQueued());
    this.#current = null;
    this.#connecting = this.#connect();
    this.#connecting.catch((error) => (this.#failed = error));
  }

  #heard(stream, message) {
    if (message.type === "committed" && message.text) console.log(message.text);
    if (message.type === "error") console.error(`error ${message.code}: ${message.message}`);
    if (stream !== this.#current) return;
    if (message.type === "speech_start") this.#speaking = true;
    // A turn cut at its length limit is no pause: the speaker is still talking.
    else if (message.type === "committed" && message.reason !== "max_turn_duration") this.#speaking = false;
  }
}

/** 16-bit PCM in one channel from a WAV file: the samples and their rate. */
function readWav(file) {
  const view = new DataView(file.buffer, file.byteOffset, file.byteLength);
  let rate = 0;
  for (let at = 12; at + 8 <= file.length; at += 8 + view.getUint32(at + 4, true)) {
    const chunk = file.toString("ascii", at, at + 4);
    if (chunk === "fmt ") {
      const [format, channels, bits] = [view.getUint16(at + 8, true), view.getUint16(at + 10, true), view.getUint16(at + 22, true)];
      if (format !== 1 || channels !== 1 || bits !== 16) throw new Error("not 16-bit PCM in one channel");
      rate = view.getUint32(at + 12, true);
    } else if (chunk === "data") {
      return { rate, pcm: file.subarray(at + 8, at + 8 + view.getUint32(at + 4, true)) };
    }
  }
  throw new Error("no audio in the file");
}

async function main([endpoint, path]) {
  if (!endpoint || !path) throw new Error("usage: node realtime.mjs <endpoint-name> <recording.wav>");
  const { rate, pcm } = readWav(await readFile(path));
  const call = new Call(endpoint, rate);
  await call.start();
  const step = (rate * 2 * CHUNK_MS) / 1000;
  for (let at = 0; at < pcm.length; at += step) {
    call.audio(pcm.subarray(at, at + step));
    await sleep(CHUNK_MS);
  }
  await call.end();
  console.log(JSON.stringify({ text: call.text, audio_s: pcm.length / 2 / rate }));
}

await main(process.argv.slice(2));
