"""Put text into the focused application.

Primary: a virtual keyboard created through /dev/uinput. This works on Wayland (KDE's KWin does not
expose the virtual-keyboard protocol that `wtype` needs) and in every app, because to the compositor
it is just another keyboard. It sends key *codes*, so it assumes a US layout.

Fallback: characters with no key on a US layout (rare once typographic punctuation is normalised)
are pasted through the Wayland clipboard.
"""

from __future__ import annotations

import logging
import subprocess
import time

log = logging.getLogger(__name__)

_LOWER = "abcdefghijklmnopqrstuvwxyz"
_DIGITS = "1234567890"
_SHIFT_DIGITS = "!@#$%^&*()"
_PUNCT = {  # unshifted char -> (key name, shifted char)
    "-": ("MINUS", "_"), "=": ("EQUAL", "+"), "[": ("LEFTBRACE", "{"), "]": ("RIGHTBRACE", "}"),
    "\\": ("BACKSLASH", "|"), ";": ("SEMICOLON", ":"), "'": ("APOSTROPHE", '"'), "`": ("GRAVE", "~"),
    ",": ("COMMA", "<"), ".": ("DOT", ">"), "/": ("SLASH", "?"),
}


def _build_keymap() -> dict[str, tuple[str, bool]]:
    """char -> (KEY_* name, needs_shift) for a US layout."""
    m: dict[str, tuple[str, bool]] = {" ": ("KEY_SPACE", False), "\t": ("KEY_TAB", False)}
    for c in _LOWER:
        m[c] = (f"KEY_{c.upper()}", False)
        m[c.upper()] = (f"KEY_{c.upper()}", True)
    for d, s in zip(_DIGITS, _SHIFT_DIGITS):
        m[d] = (f"KEY_{d}", False)
        m[s] = (f"KEY_{d}", True)
    for c, (name, shifted) in _PUNCT.items():
        m[c] = (f"KEY_{name}", False)
        m[shifted] = (f"KEY_{name}", True)
    return m


KEYMAP = _build_keymap()


class Injector:
    def type(self, text: str) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def session_end(self) -> None:
        pass


class UInputInjector(Injector):
    def __init__(self, delay_ms: float = 1.0, paste_keys: str = "ctrl+v") -> None:
        from evdev import UInput, ecodes

        self._e = ecodes
        self._delay = delay_ms / 1000
        self._paste = [self._key(k) for k in paste_keys.lower().split("+")]
        caps = {ecodes.EV_KEY: sorted({getattr(ecodes, n) for n, _ in KEYMAP.values()} | {ecodes.KEY_LEFTSHIFT, ecodes.KEY_LEFTCTRL, ecodes.KEY_V, ecodes.KEY_BACKSPACE})}
        self._ui = UInput(caps, name="sttd virtual keyboard")
        time.sleep(0.6)  # let the compositor notice the new device before the first key
        log.info("uinput keyboard ready")

    def _key(self, name: str) -> int:
        names = {"ctrl": "KEY_LEFTCTRL", "shift": "KEY_LEFTSHIFT", "alt": "KEY_LEFTALT", "super": "KEY_LEFTMETA"}
        return getattr(self._e, names.get(name, f"KEY_{name.upper()}"))

    def type(self, text: str) -> None:
        run: list[str] = []
        for ch in text:
            if ch in KEYMAP:
                run.append(ch)
            else:
                self._type_ascii("".join(run))
                run.clear()
                self._paste_text(ch)
        self._type_ascii("".join(run))

    def _type_ascii(self, text: str) -> None:
        if not text:
            return
        e, ui = self._e, self._ui
        shift_down = False
        for ch in text:
            name, shift = KEYMAP[ch]
            code = getattr(e, name)
            if shift != shift_down:
                ui.write(e.EV_KEY, e.KEY_LEFTSHIFT, int(shift))
                shift_down = shift
            ui.write(e.EV_KEY, code, 1)
            ui.write(e.EV_KEY, code, 0)
            ui.syn()
            if self._delay:
                time.sleep(self._delay)
        if shift_down:
            ui.write(e.EV_KEY, e.KEY_LEFTSHIFT, 0)
            ui.syn()

    def _paste_text(self, text: str) -> None:
        old = _clipboard_get()
        _clipboard_set(text)
        time.sleep(0.03)
        for code in self._paste:
            self._ui.write(self._e.EV_KEY, code, 1)
        for code in reversed(self._paste):
            self._ui.write(self._e.EV_KEY, code, 0)
        self._ui.syn()
        time.sleep(0.12)  # the target app reads the clipboard asynchronously
        if old is not None:
            _clipboard_set(old)

    def close(self) -> None:
        self._ui.close()


class ClipboardInjector(Injector):
    """No key synthesis available: collect the dictation and leave it on the clipboard."""

    def __init__(self) -> None:
        self._text = ""

    def type(self, text: str) -> None:
        self._text += text
        _clipboard_set(self._text)

    def session_end(self) -> None:
        self._text = ""


class StdoutInjector(Injector):
    """For tests and `sttd --dry-run`."""

    def type(self, text: str) -> None:
        print(text, end="", flush=True)


def _clipboard_get() -> str | None:
    try:
        r = subprocess.run(["wl-paste", "--no-newline", "--type", "text/plain"], capture_output=True, timeout=0.5)
        return r.stdout.decode() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _clipboard_set(text: str) -> None:
    try:
        subprocess.run(["wl-copy", "--", text], timeout=1, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("clipboard unavailable: %s", exc)


def make_injector(mode: str, delay_ms: float, paste_keys: str) -> Injector:
    if mode == "uinput":
        try:
            return UInputInjector(delay_ms, paste_keys)
        except Exception as exc:  # noqa: BLE001 - evdev raises its own UInputError
            log.error("cannot use /dev/uinput (%s); falling back to clipboard mode. Run packaging/install-system.sh", exc)
    return ClipboardInjector()
