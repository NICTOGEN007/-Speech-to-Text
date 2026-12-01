# sttd: local speech-to-text dictation

Press a hotkey, speak English, and the words are typed into the focused app while you talk.
Fully offline and free: faster-whisper (`large-v3-turbo`) on an NVIDIA GPU, Silero VAD, and a
virtual keyboard (uinput) for typing on Wayland. Built for KDE Plasma on Linux; see `PLAN.md`.

## Install
```sh
sudo packaging/install-system.sh   # once: lets your user create a virtual keyboard (/dev/uinput)
packaging/install.sh               # syncs deps, enables the systemd user service, binds Meta+H
```
Requires `uv`, an NVIDIA GPU with a recent driver (CPU fallback: `small.en`), PipeWire, `wl-clipboard`.
The first start downloads the model (~1.6 GB), then it runs offline.

## Use
`sttctl toggle` (or Meta+H after re-login), `sttctl start|stop|status`. Config: `~/.config/sttd/config.toml`
(see `src/sttd/config.py` for options). Logs: `journalctl --user -u sttd -f`.

## Develop
```sh
uv run pytest
uv run python scripts/replay.py tests/fixtures/jfk.flac --realtime
```

Not done yet: benchmark script / Parakeet backend, hold-to-talk, tray icon.

## License

Released under the [MIT License](LICENSE).
