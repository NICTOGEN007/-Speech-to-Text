from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Word:
    text: str  # as the model wrote it, punctuation attached, no surrounding spaces
    start: float  # seconds from the start of the audio passed in
    end: float
    prob: float = 1.0


class Transcriber(Protocol):
    def transcribe(self, audio: np.ndarray, prompt: str | None = None, final: bool = False) -> list[Word]:
        """Transcribe 16 kHz mono float32 audio into words with timestamps."""
        ...
