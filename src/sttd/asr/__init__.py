from __future__ import annotations

from ..config import Config
from .base import Transcriber, Word

__all__ = ["Transcriber", "Word", "load_asr"]


def load_asr(cfg: Config) -> Transcriber:
    if cfg.backend == "whisper":
        from .whisper import WhisperASR

        return WhisperASR(cfg)
    raise ValueError(f"unknown ASR backend {cfg.backend!r}")
