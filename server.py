"""Wyoming speech-to-text server for streaming sherpa-onnx transducer models.

Works with streaming (online) k2 / sherpa-onnx transducers such as VoxNexus-ASR
(streaming Zipformer2). Generic ONNX ASR servers expect offline encoders and can't
load these. Audio is fed to the recognizer as it arrives, so the transcript is
ready almost as soon as the speaker stops.

The model directory must contain encoder.onnx, decoder.onnx, joiner.onnx and tokens.txt.
"""

import argparse
import asyncio
import logging
import os
from functools import partial

import numpy as np
import sherpa_onnx
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info
from wyoming.server import AsyncEventHandler, AsyncServer

__version__ = "0.1.0"
_LOGGER = logging.getLogger("wyoming_sherpa_streaming")
RATE = 16000


def build_recognizer(args) -> sherpa_onnx.OnlineRecognizer:
    p = partial(os.path.join, args.model_dir)
    for f in ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt"):
        if not os.path.isfile(p(f)):
            raise SystemExit(f"Missing {p(f)} (see README: Getting the model)")
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=p("tokens.txt"),
        encoder=p("encoder.onnx"),
        decoder=p("decoder.onnx"),
        joiner=p("joiner.onnx"),
        num_threads=args.threads,
        sample_rate=RATE,
        feature_dim=80,
        decoding_method=args.decoding_method,
        max_active_paths=args.max_active_paths,
    )


def result_text(rec, stream) -> str:
    r = rec.get_result(stream)
    return (r if isinstance(r, str) else getattr(r, "text", "")).strip()


class Handler(AsyncEventHandler):
    def __init__(self, info: Info, rec, lock: asyncio.Lock, tail_s: float, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.info = info
        self.rec = rec
        self.lock = lock
        self.tail_s = tail_s
        self.conv = AudioChunkConverter(rate=RATE, width=2, channels=1)
        self.stream = None
        self.leftover = b""

    def _feed(self, samples: np.ndarray) -> None:
        self.stream.accept_waveform(RATE, samples)
        self._decode()

    def _decode(self) -> None:
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)

    def _finish(self) -> None:
        # The encoder works in chunks plus lookahead, so the last words only
        # come out once enough trailing silence has been pushed through.
        self.stream.accept_waveform(RATE, np.zeros(int(self.tail_s * RATE), dtype=np.float32))
        self.stream.input_finished()
        self._decode()

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info.event())
            return True

        if Transcribe.is_type(event.type) or AudioStart.is_type(event.type):
            if self.stream is None:
                self.stream = self.rec.create_stream()
            return True

        if AudioChunk.is_type(event.type):
            if self.stream is None:
                self.stream = self.rec.create_stream()
            chunk = AudioChunk.from_event(event)
            if (chunk.rate, chunk.width, chunk.channels) != (RATE, 2, 1):
                chunk = self.conv.convert(chunk)
            # Chunks can split a 16-bit sample; carry the odd byte to the next one.
            data = self.leftover + chunk.audio
            cut = len(data) - (len(data) % 2)
            self.leftover = data[cut:]
            samples = np.frombuffer(data[:cut], dtype=np.int16).astype(np.float32) / 32768.0
            async with self.lock:
                await asyncio.to_thread(self._feed, samples)
            return True

        if AudioStop.is_type(event.type):
            if self.stream is None:
                self.stream = self.rec.create_stream()
            async with self.lock:
                await asyncio.to_thread(self._finish)
                text = result_text(self.rec, self.stream)
            _LOGGER.info("Transcript: %s", text)
            await self.write_event(Transcript(text=text).event())
            self.stream = None
            self.leftover = b""
            return False

        return True


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--uri", default="tcp://0.0.0.0:10300")
    ap.add_argument("--model-dir", default="/data/model")
    ap.add_argument("--model-name", default="VoxNexus-ASR-en-24M-v1", help="Name shown in Home Assistant")
    ap.add_argument("--language", default="en", help="Language code reported to Home Assistant")
    ap.add_argument("--attribution-name", default="VoxNexus")
    ap.add_argument("--attribution-url", default="https://www.voxnexus.ai/")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--decoding-method", default="modified_beam_search", choices=["greedy_search", "modified_beam_search"])
    ap.add_argument("--max-active-paths", type=int, default=4)
    ap.add_argument("--tail-seconds", type=float, default=2.0, help="Silence pushed through after speech ends to flush the last words")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO)

    rec = build_recognizer(args)
    attribution = Attribution(name=args.attribution_name, url=args.attribution_url)
    info = Info(
        asr=[
            AsrProgram(
                name="sherpa-streaming",
                description="Streaming sherpa-onnx transducer",
                attribution=Attribution(name="wyoming-sherpa-streaming", url="https://github.com/k2-fsa/sherpa-onnx"),
                installed=True,
                version=__version__,
                models=[
                    AsrModel(
                        name=args.model_name,
                        description=args.model_name,
                        attribution=attribution,
                        installed=True,
                        languages=[args.language],
                        version="1",
                    )
                ],
            )
        ]
    )
    _LOGGER.info("Ready on %s (model %s, %d threads)", args.uri, args.model_name, args.threads)
    server = AsyncServer.from_uri(args.uri)
    await server.run(partial(Handler, info, rec, asyncio.Lock(), args.tail_seconds))


if __name__ == "__main__":
    asyncio.run(main())
