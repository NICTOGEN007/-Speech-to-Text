"""Live transcription: VAD segmentation + LocalAgreement-2 commits.

Audio arrives as 32 ms frames. While someone is speaking, the growing utterance is re-transcribed
every `step_ms`. A word is *committed* (and therefore typed, permanently) only when two consecutive
passes produced the same words up to and including it, and it is not the newest word of the latest
pass (that one is still being said and its punctuation can still change). Committed text is never
revised, so the injector never needs to backspace.

When the speaker pauses, the final decode is started speculatively (`speculative_silence_ms` into
the pause) so that by the time the pause is long enough to end the utterance the result is ready.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable

import numpy as np

from .asr.base import Transcriber, Word
from .config import Config
from .postprocess import is_hallucination
from .vad import FRAME, SileroVAD

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
FRAME_MS = FRAME * 1000 // SAMPLE_RATE  # 32


def _frames(ms: float) -> int:
    return max(1, round(ms / FRAME_MS))


def common_prefix_len(a: list[Word], b: list[Word]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x.text != y.text:
            break
        n += 1
    return n


class Streamer:
    def __init__(self, cfg: Config, asr: Transcriber, vad: SileroVAD, emit: Callable[[str], None]) -> None:
        self.cfg, self.asr, self.vad, self.emit = cfg, asr, vad, emit
        self.thr = cfg.vad_threshold
        self.neg_thr = max(0.05, cfg.vad_threshold - 0.15)
        self.step_frames = _frames(cfg.step_ms)
        self.end_frames = _frames(cfg.min_silence_ms)
        self.spec_frames = min(_frames(cfg.speculative_silence_ms), self.end_frames - 1) if self.end_frames > 1 else 0
        self.min_speech_frames = _frames(cfg.min_speech_ms)
        self.trim_frames = _frames(cfg.trim_after_s * 1000)
        self.max_frames = _frames(cfg.max_segment_s * 1000)
        self._preroll: deque[np.ndarray] = deque(maxlen=_frames(cfg.preroll_ms))
        self.context = ""
        self._end_segment()

    # -- public ------------------------------------------------------------------------------

    def reset(self) -> None:
        """Start of a new dictation session."""
        self.context = ""
        self._preroll.clear()
        self.vad.reset()
        self._end_segment()

    @property
    def in_speech(self) -> bool:
        return self._in_seg and self._silence == 0

    def feed(self, frame: np.ndarray) -> None:
        p = self.vad(frame)
        if not self._in_seg:
            self._preroll.append(frame)
            if p >= self.thr:
                self._begin()
            return

        self._buf.append(frame)
        speaking = p >= (self.neg_thr if self._last_speech else self.thr)
        self._last_speech = speaking
        self._since += 1
        if speaking:
            self._speech += 1
            self._silence = 0
            self._spec = None  # speech resumed: the speculative result is stale
        else:
            self._silence += 1

        if self._silence >= self.end_frames or len(self._buf) >= self.max_frames:
            self.flush()
        elif speaking:
            if self._since >= self.step_frames and self._speech >= self.min_speech_frames:
                self._partial()
        elif self._silence == self.spec_frames and self._spec is None and self._speech >= self.min_speech_frames:
            self._spec = self._decode(final=True)

    def flush(self) -> None:
        """End the current utterance now: decode what is buffered and commit all of it."""
        if not self._in_seg:
            return
        if self._speech >= self.min_speech_frames:
            words = self._spec if self._spec is not None else self._decode(final=True)
            self._emit(self._filter(words)[self._committed :])
        self._end_segment()

    # -- internals ---------------------------------------------------------------------------

    def _end_segment(self) -> None:
        self._in_seg = False
        self._buf: list[np.ndarray] = []
        self._speech = self._silence = self._since = 0
        self._last_speech = False
        self._committed = 0
        self._prev: list[Word] | None = None
        self._spec: list[Word] | None = None
        self._preroll.clear()

    def _begin(self) -> None:
        self._in_seg = True
        self._buf = list(self._preroll)
        self._speech, self._silence, self._since = 1, 0, 0
        self._last_speech = True
        self._committed = 0
        self._prev = None
        self._spec = None

    def _decode(self, final: bool) -> list[Word]:
        # drop most of the trailing silence: it adds latency and invites hallucinations
        keep_tail = _frames(250)
        frames = self._buf[: len(self._buf) - max(0, self._silence - keep_tail)]
        audio = np.concatenate(frames)
        return self.asr.transcribe(audio, self.context or None, final=final)

    def _filter(self, words: list[Word]) -> list[Word]:
        # a short blip decoded as a stock phrase or a repeated word is almost certainly noise, not speech
        if self._speech * FRAME_MS < 2000 and is_hallucination(" ".join(w.text for w in words)):
            log.debug("dropped likely hallucination: %r", [w.text for w in words])
            return []
        return words

    def _partial(self) -> None:
        self._since = 0
        words = self._filter(self._decode(final=False))
        prev, self._prev = self._prev, words
        if prev is None:
            return
        # hold the newest word back: it may still be mid-word or about to gain punctuation
        agreed = min(common_prefix_len(prev, words), len(words) - 1)
        if agreed > self._committed:
            self._emit(words[self._committed : agreed])
            self._committed = agreed
            self._maybe_trim(words)

    def _maybe_trim(self, words: list[Word]) -> None:
        """Keep the re-transcribed window short by dropping audio that is fully committed."""
        if len(self._buf) < self.trim_frames or self._committed < 1:
            return
        cut = int(words[self._committed - 1].end * SAMPLE_RATE) // FRAME
        if cut < _frames(1000) or cut > len(self._buf) - _frames(500):
            return
        self._buf = self._buf[cut:]
        self._committed = 0
        self._prev = None
        self._spec = None
        log.debug("trimmed %d ms of committed audio", cut * FRAME_MS)

    def _emit(self, words: list[Word]) -> None:
        text = " ".join(w.text for w in words)
        if not text:
            return
        self.context = (self.context + " " + text)[-self.cfg.context_chars :].strip()
        log.debug("commit: %r (t=%.2f)", text, time.monotonic())
        self.emit(text)
