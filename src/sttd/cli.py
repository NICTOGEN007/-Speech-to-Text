"""sttctl: talk to the running sttd."""

from __future__ import annotations

import argparse
import sys

from .config import socket_path
from .ipc import request


def main() -> None:
    ap = argparse.ArgumentParser(prog="sttctl", description="Control the sttd dictation daemon")
    ap.add_argument("command", choices=["toggle", "start", "stop", "status", "quit"])
    ap.add_argument("-q", "--quiet", action="store_true", help="print nothing on success")
    args = ap.parse_args()
    try:
        reply = request(socket_path(), args.command)
    except (FileNotFoundError, ConnectionRefusedError):
        sys.exit("sttd is not running (try: systemctl --user start sttd)")
    except OSError as exc:
        sys.exit(f"cannot reach sttd: {exc}")
    if not reply.get("ok"):
        sys.exit(f"sttd: {reply.get('error', 'failed')}")
    if not args.quiet:
        print(reply.get("state", "ok"))


if __name__ == "__main__":
    main()
