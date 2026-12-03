# wyoming-sherpa-streaming

A small [Wyoming](https://github.com/rhasspy/wyoming) speech-to-text server for **streaming** [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) transducer models. Its purpose is to run them as local speech-to-text for **Home Assistant Assist**.

I built it to run [VoxNexus](https://www.voxnexus.ai/)'s `VoxNexus-ASR-en-24M-v1`, a 24M-parameter streaming Zipformer2 model, in Home Assistant. Generic ONNX ASR servers (such as wyoming-onnx-asr) can't load it, because they expect offline encoders and this export is streaming-only. Any streaming sherpa-onnx transducer with `encoder.onnx`, `decoder.onnx`, `joiner.onnx` and `tokens.txt` should work.

Audio is decoded **while you're still talking**, so the transcript is ready about 60 ms after you stop.

## Getting the model (VoxNexus)

The model files are **not** in this repo. VoxNexus gates them on Hugging Face under their own license (the VoxNexus ASR Community License: free for personal, research and non-commercial use; read it before using it in a product).

1. Log in at huggingface.co, open [voxnexusai/VoxNexus-ASR-en-24M-v1](https://huggingface.co/voxnexusai/VoxNexus-ASR-en-24M-v1) and accept the license.
2. Create a **Read** token (Settings → Access Tokens).
3. Download the int8 ONNX files (about 27 MB) into `./model`:

       HF_TOKEN=hf_xxx ./download_model.sh

## Running it

    docker compose -f docker-compose.example.yml up -d --build

Then in Home Assistant, go to **Settings → Devices & services → Add integration → Wyoming Protocol**. Enter the container name as the host (if HA is on the same Docker network) or this machine's IP, and port `10300`. Then pick it as **Speech-to-text** in **Settings → Voice assistants**.

Options:

| Flag | Default | Notes |
|:--|:--|:--|
| `--model-dir` | `/data/model` | folder with encoder/decoder/joiner.onnx + tokens.txt |
| `--threads` | `2` | 1 is enough on slow hardware (see below) |
| `--decoding-method` | `modified_beam_search` | `greedy_search` is slightly faster |
| `--tail-seconds` | `2.0` | silence pushed through at the end so the last words come out |
| `--model-name`, `--language` | VoxNexus, `en` | what Home Assistant shows |

## How it did in my house

Each engine got the same 22 recordings of my voice from a kitchen voice satellite. They were sent at real-time speed, as if spoken live, with three conditions: close and quiet, across the room, and with the TV on. "Latency" is from the end of the audio to the transcript. "HA understood" means HA's local intent matcher got the same result as from the exact script. The test machine is an Intel i5-9500 with no GPU. Small sample, one speaker.

| Engine | Word error rate | HA understood | Latency (median / p90) | RAM |
|:--|:--|:--|:--|:--|
| **VoxNexus 24M** (this server) | 3.2 % | 21 / 22 | **57 / 85 ms** | ~140 MB |
| Parakeet TDT 0.6B v2 (int8) | 1.6 % | 22 / 22 | 274 / 663 ms | ~1.3 GB |
| Whisper small (int8) | 3.2 % | 22 / 22 | 1812 / 1991 ms | |
| Whisper base (int8) | 4.8 % | 20 / 22 | 876 / 995 ms | |
| Whisper tiny (int8) | 15.1 % | 19 / 22 | 445 / 524 ms | |

### On slow hardware

I didn't have a Pi, so I limited Docker's CPU allowance to approximate small boxes. Same recordings, real-time pacing, 1 thread. This shows how much CPU each engine needs; it is not a real Raspberry Pi benchmark.

| Engine | CPU allowed | Latency (median / p90) | RAM |
|:--|:--|:--|:--|
| **VoxNexus 24M** | 1 core | **71 / 94 ms** | ~105 MB |
| **VoxNexus 24M** | ½ core | **100 / 136 ms** | |
| Whisper tiny | 1 core | 1020 / 1107 ms | ~260 MB |
| Whisper tiny | ½ core | 1935 / 2122 ms | |
| Whisper base | 1 core | 2282 / 2533 ms | ~860 MB |

Accuracy didn't change with less CPU, only speed. Because VoxNexus decodes while you speak, a slow CPU mostly keeps up during the sentence instead of making you wait at the end.

## Gotchas this handles

- **Missing final words.** Streaming transducers only emit the last words after enough trailing audio, so the server pushes `--tail-seconds` of silence before finishing.
- **Odd-sized audio chunks.** HA can split a 16-bit sample across chunks; the leftover byte is carried over.
- **One recognizer, many clients.** Decoding is serialized with a lock. That's fine for a few satellites; each request gets its own stream.

## License

The server code is MIT licensed (see `LICENSE`). Models have their own licenses; VoxNexus models are covered by the VoxNexus ASR Community License, not by this repo.
