# sttd: Local Speech-to-Text Dictation, Plan

## Goal

Press a hotkey, speak English, and the words are typed into whichever app has focus, appearing
**while you are still speaking**. Everything runs locally on this machine: no cloud, no
accounts, no cost, and audio never leaves the laptop.

**Target machine:** RTX 4060 Laptop (8 GB VRAM), 20 threads, 16 GB RAM, CachyOS, KDE Plasma on Wayland, PipeWire.

## Requirements

| # | Requirement | Target |
|---|-------------|--------|
| R1 | Free and open source, fully offline | No paid APIs, no network calls at runtime |
| R2 | Low latency | First words appear about 1 s after you say them. Final text appears < 700 ms after you stop speaking |
| R3 | Works in any app | Browser, editor, chat, terminal, all on Wayland |
| R4 | Zero startup cost | Model stays loaded in memory, so pressing the hotkey starts recording within 100 ms |
| R5 | English accuracy | Punctuation and capitalization included. Benchmark WER (word error rate) ≤ 8% on your own voice |
| R6 | Never types junk | No hallucinated "Thank you." on silence. Typed text is never rewritten afterwards |

## Architecture

```
 KDE global shortcut ──► sttctl toggle ──(unix socket)──► sttd daemon  (systemd --user service)
                                                          │
   mic ─► AudioCapture ─► VAD ─► StreamingTranscriber ─► PostProcessor ─► Injector ─► focused app
         (16 kHz mono)  (Silero) (warm model on GPU,     (spacing, casing  (uinput virtual
                                  LocalAgreement commit)  continuity, vocab)  keyboard; clipboard
                                                                              fallback)
                                                          └─► Feedback (start/stop sound, KDE notification/tray)
```

### Component decisions

| Component | Choice | Why |
|-----------|--------|-----|
| Language / env | Python 3.12 managed by `uv` | Best ASR ecosystem. Pinning 3.12 avoids missing wheels on CachyOS's newer system Python |
| ASR engine (default) | **faster-whisper** with `large-v3-turbo` or `distil-large-v3.5`, CUDA float16 | Mature and robust, handles punctuation well, uses about 2 GB VRAM, transcribes a 10 s clip in about 0.2–0.3 s on a 4060 |
| ASR engine (challenger) | **NVIDIA Parakeet TDT 0.6B** (English) via `onnx-asr`/`sherpa-onnx` | Often faster and more accurate for English. Phase 0 benchmarks decide between the two |
| CPU fallback | `small.en` / `base.en` (faster-whisper int8) | Used on battery or when the GPU is unavailable |
| Audio capture | `sounddevice` (PortAudio → PipeWire) | Simple callback stream at 16 kHz mono float32 |
| Voice activity detection (VAD) | Silero VAD (ONNX) | Detects when speech starts and ends, drops silence so the model has no chance to hallucinate on it, and tells us when to finalize a segment |
| Streaming strategy | **LocalAgreement-2** (as used in `whisper_streaming`) | Re-transcribes the growing buffer about every 0.5 s and commits a word once two passes agree on it. Committed words are typed immediately and never revised, so no backspacing is ever needed |
| Text injection | **python-evdev `UInput` virtual keyboard** | Works on KDE Wayland, where `wtype` does not because KWin doesn't expose the virtual-keyboard protocol to normal apps. Needs no daemon, only a udev rule for `/dev/uinput` |
| Injection fallback | `wl-copy` + Ctrl+V (Ctrl+Shift+V in terminals) | For non-ASCII characters or non-US keyboard layouts |
| Hotkey (v1) | KDE custom shortcut that runs `sttctl toggle` | Supported and reliable, with no keyboard-snooping permissions |
| Hotkey (v2) | xdg-desktop-portal **GlobalShortcuts** over D-Bus | Reports both key press and release, which enables hold-to-talk. Plasma 6 supports it |
| IPC | Unix socket at `$XDG_RUNTIME_DIR/sttd.sock` | Commands: `toggle`, `start`, `stop`, `status`, `reload` |
| Config | TOML at `~/.config/sttd/config.toml` | Model, device, VAD thresholds, custom vocabulary, injection mode |
| Autostart | `systemd --user` unit | Starts at login and restarts automatically if it crashes |

## Latency budget (stop speaking → text typed)

| Stage | Budget |
|-------|--------|
| VAD end-of-speech silence window | 300–400 ms (configurable) |
| Final transcription pass (GPU, warm) | 150–300 ms |
| Post-processing + typing (~2 ms per key) | < 50 ms for a typical tail |
| **Total** | **≈ 500–700 ms** |

While you speak, words are committed about 0.5–1 s behind your voice.

## Project layout

```
sst-system/
├── pyproject.toml              # uv project; entry points: sttd, sttctl
├── src/sttd/
│   ├── __main__.py             # daemon: wires components, event loop
│   ├── config.py               # TOML loading, defaults, validation
│   ├── audio.py                # mic stream → ring buffer
│   ├── vad.py                  # Silero VAD wrapper, speech segmentation
│   ├── asr/
│   │   ├── base.py             # Transcriber protocol (transcribe(audio, prompt) → words+timestamps)
│   │   ├── whisper.py          # faster-whisper backend
│   │   └── parakeet.py         # Parakeet ONNX backend
│   ├── streaming.py            # LocalAgreement commit logic
│   ├── postprocess.py          # spacing between commits, capitalization continuity, vocab replacements, hallucination filter
│   ├── inject.py               # uinput keyboard + clipboard fallback
│   ├── ipc.py                  # unix socket server/client
│   ├── feedback.py             # sounds, notifications
│   └── cli.py                  # sttctl
├── scripts/bench.py            # WER + latency benchmark across models
├── packaging/
│   ├── sttd.service            # systemd user unit
│   └── 99-sttd-uinput.rules    # udev rule granting /dev/uinput access
└── tests/                      # streaming, postprocess and IPC unit tests against recorded fixtures
```

## Phases

### Phase 0: Spike and benchmark (≈ ½ day)
- Set up `uv` with Python 3.12. Install `faster-whisper` plus the pip-provided cuBLAS/cuDNN 12 libraries, then confirm CUDA works.
- Record about 20 clips of your own voice (short commands, long sentences, technical words) with reference transcripts.
- `scripts/bench.py`: measure WER, real-time factor, and cold vs warm latency for turbo, distil-large-v3.5, Parakeet, and small.en (CPU).
- Check that a uinput virtual keyboard can type into Firefox, Kate, Konsole and a chat app.
- **Exit:** default model chosen, injection proven to work on this desktop.

### Phase 1: MVP push-to-dictate (≈ 1 day)
- Daemon with the model kept loaded. `sttctl toggle` bound to a KDE shortcut (e.g. Meta+H).
- Record → VAD-trimmed → transcribe the whole utterance → type it.
- Start and stop sounds. Filter out known hallucination phrases.
- **Exit:** a usable dictation loop with < 700 ms from stopping to seeing text.

### Phase 2: Live streaming (≈ 1–2 days)
- LocalAgreement-2 commit loop, so words are typed while you talk.
- Segment boundaries come from VAD. Each segment gets the recent committed text as its prompt, so context carries over.
- Post-processing: correct spacing and capitalization across commits, never retype committed text.
- **Exit:** words appear about 1 s behind speech, and committed text is never corrected after the fact.

### Phase 3: Seamless polish (≈ 1–2 days)
- `systemd --user` autostart and the udev rule installed by an `install.sh`.
- Hold-to-talk via the GlobalShortcuts portal (keeping toggle as an option).
- Tray icon or KDE notification showing idle / listening / transcribing.
- Custom vocabulary (names, jargon) via prompt/hotwords plus regex replacements.
- Paste fallback that knows about terminals. Follow the system default mic when it changes.

### Phase 4: Hardening (≈ 1 day)
- Fall back from GPU to CPU automatically. Optional "battery mode" that unloads the model from the dGPU after N minutes idle.
- Recover from errors: mic unplugged, GPU out of memory, socket errors.
- Unit tests over recorded fixtures, plus a regression check with `bench.py`.

## Risks and mitigations

| Risk | Mitigation |
|------|------------|
| Typing on Wayland is restricted | uinput works at the kernel level. Clipboard paste is the fallback. Validated in Phase 0 before anything else is built |
| uinput sends keycodes, so the keyboard layout matters | Assume a US layout and route non-ASCII characters through the clipboard. A layout setting goes in the config |
| Whisper hallucinates on silence or noise | VAD gating, `no_speech_prob` threshold, phrase blocklist, and minimum speech duration |
| Laptop dGPU stays awake and drains battery | Battery mode (CPU model or idle unload). Measured in Phase 4 |
| CUDA/cuDNN version mismatch on a rolling distro | Use the pip-provided `nvidia-*-cu12` libraries inside the venv, not system CUDA |
| Focus changes mid-dictation | Text goes to the newly focused window. This is documented, and a hotkey stops dictation instantly |

## Open decisions (defaults chosen; easy to change)
- Hotkey: **Meta+H**, toggle mode first, hold-to-talk in Phase 3.
- Voice commands ("new line", "delete that"): out of scope for v1, but the post-processor has a hook for them.
- Overlay showing partial text: out of scope. Feedback comes from the tray and sounds.
