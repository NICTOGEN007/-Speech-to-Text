#!/bin/sh
# One-time, needs root: grant the desktop user access to /dev/uinput.
set -e
[ "$(id -u)" = 0 ] || { echo "run with sudo: sudo $0"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
rm -f /etc/udev/rules.d/99-sttd-uinput.rules
install -m 644 "$here/70-sttd-uinput.rules" /etc/udev/rules.d/70-sttd-uinput.rules
echo uinput > /etc/modules-load.d/sttd-uinput.conf
modprobe uinput
udevadm control --reload-rules
udevadm trigger --name-match=uinput --action=add
echo "done. /dev/uinput now:"; ls -l /dev/uinput
getfacl /dev/uinput 2>/dev/null | grep -E "user:" || true
