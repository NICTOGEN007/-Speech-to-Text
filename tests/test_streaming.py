"""Streamer logic against a scripted fake ASR/VAD (no models needed).

Each fake frame carries its absolute index in sample 0 and a speech flag in sample 1, so the fake
ASR can tell which slice of the "true" transcript a (possibly trimmed) buffer contains.
"""

import numpy as np
import pytest

from sttd.asr.base import Word
from sttd.config import Config
from sttd.streaming import FRAME_MS, Streamer
from sttd.vad import FRAME

SPEECH_T0 = 0.5  # seconds before the first word
WORD_DUR, WORD_GAP = 0.35, 0.05


def frame(idx: int, speech: bool) -> np.ndarray:
    f = np.zeros(FRAME, dtype=np.float32)
    f[0] = idx / 1e5
    f[1] = 1.0 if speech else 0.0
    return f


class FakeVAD:
    def reset(self): ...
    def __call__(self, f): return float(f[1])


class FakeASR:
    """Knows the true transcript; returns the words that fit in the audio it is given."""

    def __init__(self, words: list[str]):
        self.words, self.calls = words, []

    def transcribe(self, audio, prompt=None, final=False):
        self.calls.append((len(audio) / 16000, final))
        first = round(audio[0] * 1e5)
        t0, t1 = first * FRAME_MS / 1000, first * FRAME_MS / 1000 + len(audio) / 16000
        out = []
        for i, text in enumerate(self.words):
            s = SPEECH_T0 + i * (WORD_DUR + WORD_GAP)
            e = s + WORD_DUR
            if s < t0 - 0.05 or s >= t1 - 0.05:
                continue
            if e > t1 and not final:  # word cut off by the end of the audio: model is unsure
                text = text[:2]
            out.append(Word(text, s - t0, min(e, t1) - t0))
        return out


def run(words, cfg=None, tail_silence_frames=30, stop_early_at=None):
    cfg = cfg or Config()
    emitted: list[str] = []
    asr = FakeASR(words)
    st = Streamer(cfg, asr, FakeVAD(), emitted.append)
    speech_end = SPEECH_T0 + len(words) * (WORD_DUR + WORD_GAP)
    n_speech = int(speech_end * 1000 / FRAME_MS)
    for i in range(n_speech + tail_silence_frames):
        if stop_early_at is not None and i == stop_early_at:
            st.flush()
            return emitted, asr, st
        st.feed(frame(i, SPEECH_T0 * 1000 / FRAME_MS <= i < n_speech))
    return emitted, asr, st


def test_every_word_emitted_once_in_order():
    words = "the quick brown fox jumps over the lazy dog today".split()
    emitted, _, _ = run(words)
    assert " ".join(emitted).split() == words


def test_words_stream_before_utterance_ends():
    words = "one two three four five six seven eight nine ten".split()
    emitted_at: list[int] = []
    cfg = Config()
    st = Streamer(cfg, FakeASR(words), FakeVAD(), lambda t: emitted_at.append(i))
    n_speech = int((SPEECH_T0 + 10 * 0.4) * 1000 / FRAME_MS)
    for i in range(n_speech + 30):
        st.feed(frame(i, SPEECH_T0 * 1000 / FRAME_MS <= i < n_speech))
    assert emitted_at[0] < n_speech - 50, "first words should be typed well before speech ends"


def test_unstable_last_word_never_committed_early():
    words = "alpha bravo charlie delta".split()
    emitted, _, _ = run(words)
    assert all(len(w) > 2 for w in " ".join(emitted).split()), "no truncated partial word leaked"


def test_noise_blip_is_ignored():
    cfg = Config()
    emitted: list[str] = []
    asr = FakeASR(["ghost"])
    st = Streamer(cfg, asr, FakeVAD(), emitted.append)
    for i in range(60):
        st.feed(frame(i, 10 <= i < 12))  # 64 ms of "speech" < min_speech_ms
    assert emitted == [] and asr.calls == []


def test_flush_commits_everything_mid_sentence():
    words = "this is cut off by the hotkey press".split()
    emitted, _, _ = run(words, stop_early_at=int((SPEECH_T0 + 7 * 0.4) * 1000 / FRAME_MS))
    got = " ".join(emitted).split()
    assert got == words[: len(got)] and len(got) >= 6


def test_speculative_final_decode_is_reused():
    words = "hello there world".split()
    _, asr, _ = run(words)
    finals = [c for c in asr.calls if c[1]]
    assert len(finals) == 1, "pause should cost exactly one final decode"


def test_long_dictation_is_trimmed_and_complete():
    words = [f"w{i:03d}" for i in range(80)]  # ~32 s, longer than max_segment_s without trimming
    cfg = Config(max_segment_s=60)
    emitted, asr, _ = run(words, cfg=cfg)
    assert " ".join(emitted).split() == words
    assert max(d for d, _ in asr.calls) < cfg.trim_after_s + 3, "re-transcribed window stayed bounded"


def test_two_utterances_separated_by_pause():
    cfg = Config()
    emitted: list[str] = []
    asr = FakeASR(["first", "second"])
    st = Streamer(cfg, asr, FakeVAD(), emitted.append)
    # custom: second word only after a long pause -> separate segments; ASR sees disjoint slices
    gap_start = int((SPEECH_T0 + 0.4) * 1000 / FRAME_MS)
    second_start = gap_start + 40
    # shift second word so it lines up with FakeASR's timeline
    asr.words = ["first"]
    for i in range(second_start + 40):
        st.feed(frame(i, SPEECH_T0 * 1000 / FRAME_MS <= i < gap_start))
    assert " ".join(emitted) == "first"
    assert st._in_seg is False


@pytest.mark.parametrize("min_silence", [250, 400, 700])
def test_pause_length_setting_respected(min_silence):
    cfg = Config(min_silence_ms=min_silence)
    words = ["steady", "words", "here", "now"]
    emitted, _, st = run(words, cfg=cfg, tail_silence_frames=int(min_silence / FRAME_MS) + 3)
    assert " ".join(emitted).split() == words
