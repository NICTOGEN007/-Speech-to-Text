"""Turns committed words into the exact text that gets typed."""

from __future__ import annotations

import re

# Characters we can type directly are plain ASCII; map common typographic ones onto it.
_ASCII_MAP = str.maketrans(
    {
        "‘": "'", "’": "'", "‚": "'", "‛": "'",
        "“": '"', "”": '"', "„": '"',
        "–": "-", "—": " - ", "−": "-",
        "…": "...", " ": " ", " ": " ", " ": " ",
    }
)

# Phrases Whisper tends to invent from noise or silence.
HALLUCINATIONS = {
    "thank you", "thanks", "thank you for watching", "thanks for watching", "bye", "you",
    "please subscribe", "subtitles by the amara org community",
}
_NORM = re.compile(r"[^a-z0-9 ]+")
_NO_SPACE_BEFORE = set(".,!?;:%)]}'’")


def normalize(text: str) -> str:
    return " ".join(_NORM.sub("", text.lower()).split())


def is_hallucination(text: str) -> bool:
    norm = normalize(text)
    if norm in HALLUCINATIONS:
        return True
    words = norm.split()
    # "go go go go go": the model looping on noise
    return len(words) >= 4 and len(set(words)) == 1


class PostProcessor:
    """Stateful across one dictation session: decides spacing between consecutive commits."""

    def __init__(self, replacements: dict[str, str] | None = None) -> None:
        self._rules = [
            (re.compile(rf"(?<!\w){re.escape(pat)}(?!\w)", re.IGNORECASE), repl)
            for pat, repl in (replacements or {}).items()
        ]
        self.reset()

    def reset(self) -> None:
        self._started = False

    def process(self, text: str) -> str:
        text = text.translate(_ASCII_MAP)
        text = " ".join(text.split())
        for rule, repl in self._rules:
            text = rule.sub(repl, text)
        if not text:
            return ""
        if self._started and text[0] not in _NO_SPACE_BEFORE:
            text = " " + text
        self._started = True
        return text
