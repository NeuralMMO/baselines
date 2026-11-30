#!/bin/sh
# Double-click launcher for the Jev survivor live viewer, on Linux and macOS.
#
# Finds the KevlerMMO folder from where this file is (it may sit inside an .app bundle or
# the build folder), then starts .venv/bin/python scripts/jev_live.py in the background
# and returns at once. jev_live.py opens the browser (or reuses a viewer already open) and
# quits by itself two minutes after the last page closes.
#
# Built into build/ by: python3 scripts/build_launcher.py

here=$(cd "$(dirname "$0")" && pwd -P)
root=${JEV_SURVIVORS_ROOT:-$here}
i=0
while [ "$i" -lt 6 ] && [ ! -f "$root/scripts/jev_live.py" ]; do
	root=$(dirname "$root")
	i=$((i + 1))
done

tell() { # a message people see even without a terminal
	if [ "$(uname)" = Darwin ]; then
		osascript -e "display dialog \"$1\" with title \"Jev Survivors\" buttons {\"OK\"} default button 1" >/dev/null 2>&1
	elif command -v zenity >/dev/null 2>&1; then
		zenity --warning --title="Jev Survivors" --text="$1" >/dev/null 2>&1
	elif command -v kdialog >/dev/null 2>&1; then
		kdialog --title "Jev Survivors" --sorry "$1" >/dev/null 2>&1
	elif command -v notify-send >/dev/null 2>&1; then
		notify-send "Jev Survivors" "$1"
	fi
	echo "$1" >&2
}

if [ ! -f "$root/scripts/jev_live.py" ]; then
	tell "Keep this launcher inside the KevlerMMO folder (or its build folder): it starts scripts/jev_live.py from there."
	exit 1
fi
py="$root/.venv/bin/python"
if [ ! -x "$py" ]; then
	tell "The game's Python environment is missing. In a terminal, run: cd $root && python3 scripts/setup_jev.py"
	exit 1
fi
mkdir -p "$root/runs/jev_agents"
cd "$root" || exit 1
nohup "$py" scripts/jev_live.py --idle-exit 120 >>runs/jev_agents/live_viewer.log 2>&1 &
exit 0
