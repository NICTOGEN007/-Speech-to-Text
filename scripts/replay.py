"""Replay an audio file through the full streaming pipeline and show when each commit happens.

    uv run python scripts/replay.py tests/fixtures/jfk.flac [--realtime] [--model large-v3-turbo] [--cpu]

With --realtime frames are fed at microphone speed, so the timestamps show the true live latency:
`t` is wall-clock since the start, `lag` is how far behind the audio the commit was.
"""

import argparse
import logging
import time

import numpy as np

from sttd import _cuda
from sttd.asr import load_asr
from sttd.config import Config
from sttd.streaming import FRAME_MS, Streamer
from sttd.vad import FRAME, SileroVAD


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--silence-s", type=float, default=1.0, help="silence appended after the file")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)

    from faster_whisper.audio import decode_audio

    cfg = Config()
    if args.model:
        cfg.model = args.model
    if args.cpu:
        cfg.device = "cpu"
    _cuda.preload()
    audio = decode_audio(args.audio, sampling_rate=16000)
    audio = np.concatenate([np.zeros(8000, np.float32), audio, np.zeros(int(args.silence_s * 16000), np.float32)])
    asr = load_asr(cfg)

    t0 = [0.0]
    pos = [0.0]
    out: list[str] = []

    def emit(text: str) -> None:
        now = time.perf_counter() - t0[0]
        print(f"t={now:6.2f}s  audio={pos[0]:6.2f}s  lag={now - pos[0]:+5.2f}s  | {text}")
        out.append(text)

    streamer = Streamer(cfg, asr, SileroVAD(), emit)
    n = len(audio) // FRAME
    t0[0] = time.perf_counter()
    for i in range(n):
        pos[0] = (i + 1) * FRAME_MS / 1000
        if args.realtime:
            time.sleep(max(0.0, pos[0] - (time.perf_counter() - t0[0])))
        streamer.feed(audio[i * FRAME : (i + 1) * FRAME])
    streamer.flush()
    print("\nFULL TEXT:", " ".join(out))


if __name__ == "__main__":
    main()
