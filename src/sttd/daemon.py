"""sttd: keeps the model warm and turns the microphone into typed text on demand."""

from __future__ import annotations

import argparse
import logging
import signal
import threading
import time
from pathlib import Path

from . import _cuda
from .config import CONFIG_PATH, Config, load_config, socket_path
from .feedback import Feedback
from .inject import Injector, StdoutInjector, make_injector
from .ipc import Server
from .postprocess import PostProcessor
from .streaming import Streamer

log = logging.getLogger("sttd")


class Daemon:
    def __init__(self, cfg: Config, dry_run: bool = False) -> None:
        self.cfg, self.dry_run = cfg, dry_run
        self.state = "loading"  # loading | idle | listening
        self._want = threading.Event()  # set while dictation is requested
        self._quit = threading.Event()
        self._server: Server | None = None
        self.feedback = Feedback(cfg.sounds, cfg.notify)

    # -- startup -----------------------------------------------------------------------------

    def load(self) -> None:
        t0 = time.perf_counter()
        _cuda.preload()
        from .asr import load_asr
        from .audio import Microphone
        from .vad import SileroVAD

        self.asr = load_asr(self.cfg)
        self.vad = SileroVAD()
        self.mic = Microphone(self.cfg.input_device)
        self.post = PostProcessor(self.cfg.replacements)
        self.injector: Injector = StdoutInjector() if self.dry_run else make_injector(
            self.cfg.inject, self.cfg.typing_delay_ms, self.cfg.paste_keys
        )
        self.streamer = Streamer(self.cfg, self.asr, self.vad, self._on_text)
        self.state = "idle"
        log.info("ready in %.1fs", time.perf_counter() - t0)

    def _on_text(self, text: str) -> None:
        out = self.post.process(text)
        if not out:
            return
        try:
            self.injector.type(out)
        except Exception:  # noqa: BLE001 - one failed keystroke batch must not end the session
            log.exception("typing failed")
            self.feedback.error("Could not type text")

    # -- control -----------------------------------------------------------------------------

    def handle(self, line: str) -> dict:
        cmd = line.split()[0] if line.split() else ""
        if cmd in ("toggle", "start", "stop") and self.state == "loading":
            return {"ok": False, "error": "model is still loading", "state": self.state}
        if cmd == "toggle":
            cmd = "stop" if self._want.is_set() else "start"
        if cmd == "start":
            self._want.set()
        elif cmd == "stop":
            self._want.clear()
        elif cmd == "status":
            pass
        elif cmd == "quit":
            self.shutdown()
        else:
            return {"ok": False, "error": f"unknown command {cmd!r}"}
        return {"ok": True, "state": "listening" if self._want.is_set() else self.state}

    def shutdown(self) -> None:
        self._quit.set()
        self._want.clear()
        if self._server:
            self._server.close()

    # -- dictation loop ----------------------------------------------------------------------

    def _worker(self) -> None:
        while not self._quit.is_set():
            if not self._want.wait(0.2):
                continue
            try:
                self._listen()
            except Exception as exc:  # noqa: BLE001 - e.g. microphone unplugged
                log.exception("dictation session failed")
                self.feedback.error(str(exc) or exc.__class__.__name__)
            finally:
                self._want.clear()
                self.state = "idle"

    def _listen(self) -> None:
        self.post.reset()
        self.streamer.reset()
        self.mic.start()
        self.state = "listening"
        self.feedback.started()
        last_voice = time.monotonic()
        try:
            while self._want.is_set() and not self._quit.is_set():
                frame = self.mic.read(0.1)
                now = time.monotonic()
                if frame is not None:
                    self.streamer.feed(frame)
                    if self.streamer.in_speech:
                        last_voice = now
                if self.cfg.auto_stop_s and now - last_voice > self.cfg.auto_stop_s:
                    log.info("no speech for %.0fs, stopping", self.cfg.auto_stop_s)
                    break
        finally:
            self.mic.stop()
            while (frame := self.mic.read_nowait()) is not None:  # audio captured before the stop
                self.streamer.feed(frame)
            self.streamer.flush()
            self.injector.session_end()
            self.feedback.stopped()

    def run(self) -> None:
        self._server = Server(socket_path(), self.handle)  # bind first so `sttctl` can say "loading"
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: self.shutdown())
        worker = threading.Thread(target=self._worker, name="dictation", daemon=True)
        threading.Thread(target=self._load_then_work, args=(worker,), daemon=True).start()
        try:
            self._server.serve_forever()
        finally:
            self._quit.set()
            worker.join(timeout=3) if worker.is_alive() else None
            if hasattr(self, "injector"):
                self.injector.close()
            self._server.close()

    def _load_then_work(self, worker: threading.Thread) -> None:
        try:
            self.load()
        except Exception:  # noqa: BLE001
            log.exception("startup failed")
            self.feedback.error("sttd failed to start; see `journalctl --user -u sttd`")
            self.shutdown()
            return
        worker.start()


def main() -> None:
    ap = argparse.ArgumentParser(description="Local speech-to-text dictation daemon")
    ap.add_argument("--config", type=Path, default=CONFIG_PATH)
    ap.add_argument("--dry-run", action="store_true", help="print text to stdout instead of typing it")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    Daemon(cfg, dry_run=args.dry_run).run()


if __name__ == "__main__":
    main()
