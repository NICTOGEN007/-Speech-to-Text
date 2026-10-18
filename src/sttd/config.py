"""Configuration: defaults overridden by ~/.config/sttd/config.toml."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

CONFIG_PATH = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "sttd" / "config.toml"


def socket_path() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/sttd-{os.getuid()}"
    Path(runtime).mkdir(parents=True, exist_ok=True)
    return Path(runtime) / "sttd.sock"


@dataclass
class Config:
    # --- ASR ---
    backend: str = "whisper"  # whisper | parakeet
    model: str = "large-v3-turbo"
    device: str = "auto"  # auto | cuda | cpu
    compute_type: str = "auto"  # auto -> float16 on cuda, int8 on cpu
    cpu_model: str = "small.en"  # used when CUDA is unavailable or fails
    language: str = "en"
    beam_partial: int = 1
    beam_final: int = 3
    # --- audio / VAD ---
    input_device: str = "pulse"  # follows the PipeWire default mic; "" = ALSA default, or a device name/index
    vad_threshold: float = 0.5
    min_silence_ms: int = 400  # silence that ends an utterance
    min_speech_ms: int = 160  # shorter bursts are ignored as noise
    preroll_ms: int = 320
    # --- streaming ---
    step_ms: int = 500  # how often the growing utterance is re-transcribed
    speculative_silence_ms: int = 190  # start the final decode early, during the pause
    trim_after_s: float = 12.0  # cut already-committed audio once the buffer is this long
    max_segment_s: float = 28.0
    context_chars: int = 200  # recent text fed back to the model as a prompt
    auto_stop_s: float = 30.0  # stop listening after this long without speech (0 = never)
    # --- text ---
    vocabulary: list[str] = field(default_factory=list)  # names/jargon the model should favour
    replacements: dict[str, str] = field(default_factory=dict)  # "pattern" -> "replacement" (word-bounded, case-insensitive)
    # --- output ---
    inject: str = "uinput"  # uinput | clipboard
    typing_delay_ms: float = 1.0
    paste_keys: str = "ctrl+v"  # used for characters that cannot be typed (ctrl+shift+v for terminals)
    # --- feedback ---
    sounds: bool = True
    notify: str = "errors"  # errors | all | off
    log_level: str = "INFO"


def load_config(path: Path | None = None) -> Config:
    path = path or CONFIG_PATH
    cfg = Config()
    if not path.exists():
        return cfg
    with path.open("rb") as f:
        data = tomllib.load(f)
    known = {f.name for f in fields(Config)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"{path}: unknown option(s): {', '.join(sorted(unknown))}")
    for key, value in data.items():
        setattr(cfg, key, value)
    return cfg
