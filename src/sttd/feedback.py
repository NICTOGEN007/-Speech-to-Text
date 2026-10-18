"""Audible and visual cues: start/stop tones, desktop notifications."""

from __future__ import annotations

import logging
import subprocess

import numpy as np

log = logging.getLogger(__name__)
_RATE = 48000


def _tone(freqs: tuple[float, ...], ms: int = 70, volume: float = 0.18) -> np.ndarray:
    parts = []
    for f in freqs:
        t = np.arange(int(_RATE * ms / 1000)) / _RATE
        env = np.minimum(1, np.minimum(t, t[-1] - t) / 0.01)  # 10 ms fades avoid clicks
        parts.append((np.sin(2 * np.pi * f * t) * env * volume).astype(np.float32))
    return np.concatenate(parts)


class Feedback:
    def __init__(self, sounds: bool, notify: str) -> None:
        self.sounds, self.notify_mode = sounds, notify
        self._start = _tone((660, 990))
        self._stop = _tone((990, 660))
        self._error = _tone((330, 220), ms=120)

    def _play(self, data: np.ndarray) -> None:
        if not self.sounds:
            return
        try:
            import sounddevice as sd

            sd.play(data, _RATE)
        except Exception as exc:  # noqa: BLE001 - feedback must never break dictation
            log.debug("sound failed: %s", exc)

    def started(self) -> None:
        self._play(self._start)
        self._notify("Listening", "Dictation on", "all")

    def stopped(self) -> None:
        self._play(self._stop)
        self._notify("Stopped", "Dictation off", "all")

    def error(self, message: str) -> None:
        self._play(self._error)
        self._notify("Dictation problem", message, "errors")

    def _notify(self, title: str, body: str, level: str) -> None:
        if self.notify_mode == "off" or (level == "all" and self.notify_mode != "all"):
            return
        try:
            subprocess.Popen(
                ["notify-send", "-a", "sttd", "-i", "audio-input-microphone", "-t", "2500", title, body],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass
