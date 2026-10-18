"""faster-whisper backend (CTranslate2). GPU float16 by default, CPU int8 as fallback."""

from __future__ import annotations

import logging
import time

import numpy as np

from .. import _cuda
from ..config import Config
from .base import Word

log = logging.getLogger(__name__)


def cuda_available() -> bool:
    _cuda.preload()
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001 - any failure means "no usable GPU"
        return False


class WhisperASR:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.hotwords = ", ".join(cfg.vocabulary) or None
        self.device, self.model_name = self._pick_device()
        self.model = self._load(self.model_name, self.device)
        log.info("ASR ready: %s on %s", self.model_name, self.device)

    # -- loading -----------------------------------------------------------------------------

    def _pick_device(self) -> tuple[str, str]:
        if self.cfg.device == "cpu" or (self.cfg.device == "auto" and not cuda_available()):
            return "cpu", self.cfg.cpu_model
        return "cuda", self.cfg.model

    def _load(self, name: str, device: str):
        from faster_whisper import WhisperModel

        compute = self.cfg.compute_type
        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"
        kwargs = dict(device=device, compute_type=compute, cpu_threads=8 if device == "cpu" else 4)
        try:
            try:
                model = WhisperModel(name, local_files_only=True, **kwargs)  # no network once cached
            except Exception:  # noqa: BLE001 - not cached yet
                log.info("model %s not cached, downloading (one-time)", name)
                model = WhisperModel(name, **kwargs)
        except Exception:
            if device == "cuda" and self.cfg.device == "auto":
                log.exception("loading %s on CUDA failed; falling back to CPU model %s", name, self.cfg.cpu_model)
                self.device, self.model_name = "cpu", self.cfg.cpu_model
                return self._load(self.cfg.cpu_model, "cpu")
            raise
        self._warmup(model)
        return model

    def _warmup(self, model) -> None:
        t0 = time.perf_counter()
        noise = (np.random.default_rng(0).standard_normal(16000 * 2) * 0.01).astype(np.float32)
        list(model.transcribe(noise, language=self.cfg.language, beam_size=1)[0])
        log.info("warm-up took %.2fs", time.perf_counter() - t0)

    # -- inference ---------------------------------------------------------------------------

    def transcribe(self, audio: np.ndarray, prompt: str | None = None, final: bool = False) -> list[Word]:
        t0 = time.perf_counter()
        segments, _ = self.model.transcribe(
            audio,
            language=self.cfg.language,
            beam_size=self.cfg.beam_final if final else self.cfg.beam_partial,
            temperature=0.0,
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
            hotwords=self.hotwords,
            word_timestamps=True,
            vad_filter=False,  # the streamer already gates on VAD
            no_speech_threshold=0.6,
            log_prob_threshold=-1.0,
            suppress_blank=True,
        )
        words: list[Word] = []
        for seg in segments:
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue
            for w in seg.words or []:
                text = w.word.strip()
                if text:
                    words.append(Word(text, w.start, w.end, w.probability))
        log.debug(
            "%s decode %.2fs audio in %.0f ms -> %d words",
            "final" if final else "partial", len(audio) / 16000, (time.perf_counter() - t0) * 1000, len(words),
        )
        return words
