"""Microphone capture: 16 kHz mono float32 in 512-sample frames, opened only while listening."""

from __future__ import annotations

import logging
import queue

import numpy as np

from .vad import FRAME

log = logging.getLogger(__name__)


class Microphone:
    def __init__(self, device: str = "") -> None:
        self.device: str | int | None = (int(device) if device.isdigit() else device) if device else None
        self._q: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()
        self._stream = None
        self.overflows = 0

    def start(self) -> None:
        import sounddevice as sd

        self._drain()
        for device in (self.device, None):
            try:
                self._stream = sd.InputStream(
                    samplerate=16000, channels=1, dtype="float32", blocksize=FRAME, device=device,
                    callback=self._callback, latency="low",
                )
                self._stream.start()
                break
            except sd.PortAudioError:
                if device is None:
                    raise
                log.warning("input device %r unavailable, using system default", device)
        log.info("microphone open: %s", sd.query_devices(self._stream.device)["name"])

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.abort()  # stop() can block forever on ALSA-over-PipeWire
                self._stream.close()
            finally:
                self._stream = None

    def read(self, timeout: float = 0.1) -> np.ndarray | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def read_nowait(self) -> np.ndarray | None:
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001 - PortAudio callback
        if status:
            self.overflows += 1
        self._q.put(indata[:, 0].copy())

    def _drain(self) -> None:
        while self.read_nowait() is not None:
            pass
