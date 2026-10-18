#!/bin/sh
# Per-user install: sync deps, install the systemd user service, add the Meta+H shortcut.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
uv sync
mkdir -p ~/.config/systemd/user ~/.local/share/applications
sed "s|@ROOT@|$root|g" packaging/sttd.service > ~/.config/systemd/user/sttd.service
systemctl --user daemon-reload
systemctl --user enable --now sttd.service

# KDE shortcut: a .desktop launcher bound to Meta+H (override with HOTKEY=...)
hotkey=${HOTKEY:-Meta+H}
cat > ~/.local/share/applications/sttd-toggle.desktop <<DESK
[Desktop Entry]
Type=Application
Name=Toggle dictation
Exec=$root/.venv/bin/sttctl toggle -q
NoDisplay=true
X-KDE-GlobalAccel-CommandShortcut=true
DESK
kwriteconfig6 --file kglobalshortcutsrc --group services --group sttd-toggle.desktop --key _launch "$hotkey"
echo "Installed. Shortcut $hotkey takes effect after you log out/in (or re-add it in System Settings > Shortcuts)."
echo "Status: systemctl --user status sttd   |  logs: journalctl --user -u sttd -f"
