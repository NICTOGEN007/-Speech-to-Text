"""Streaming Silero VAD (v6 ONNX model bundled with faster-whisper), one 512-sample frame at a time."""

from __future__ import annotations

from pathlib import Path

import numpy as np

FRAME = 512  # samples @ 16 kHz = 32 ms
_CONTEXT = 64


class SileroVAD:
    def __init__(self) -> None:
        import faster_whisper
        import onnxruntime as ort

        path = Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"], sess_options=opts)
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._ctx = np.zeros(_CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """Speech probability (0..1) for one 512-sample frame."""
        x = np.concatenate([self._ctx, frame]).astype(np.float32)[None, :]
        out, self._h, self._c = self._session.run(None, {"input": x, "h": self._h, "c": self._c})
        self._ctx = frame[-_CONTEXT:]
        return float(out.reshape(-1)[0])
