#!/usr/bin/env python3
"""Set up the Python environment the Jev survivor game needs, on Windows, Linux or macOS.

    python scripts/setup_jev.py              # Windows
    python3 scripts/setup_jev.py             # Linux / macOS

Creates .venv with Python 3.10 (Neural MMO 2.1 needs it) and installs nmmo 2.1.2 and
pytest. That is enough for the game, the live viewer, the benchmark reader and the fast
tests; the training stack (torch, pufferlib) is `python scripts/dev_setup.py`.

Uses uv when it is installed (it fetches Python 3.10 by itself); otherwise it needs a
Python 3.10 on the PATH (python3.10, or `py -3.10` on Windows). Safe to run again: an
existing .venv is kept and only the packages are installed.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VENV = REPO / ".venv"
PACKAGES = ["nmmo==2.1.2", "pytest"]


def venv_python() -> Path:
	if os.name == "nt":
		return VENV / "Scripts" / "python.exe"
	return VENV / "bin" / "python"


def run(cmd: list) -> None:
	print("$ " + " ".join(str(c) for c in cmd), flush=True)
	subprocess.run([str(c) for c in cmd], check=True, cwd=REPO)


def python310() -> list | None:
	"""A command that runs Python 3.10, or None."""
	candidates = [["python3.10"], ["py", "-3.10"], [sys.executable], ["python3"], ["python"]]
	for cmd in candidates:
		if shutil.which(cmd[0]) is None:
			continue
		try:
			out = subprocess.run(
				[*cmd, "-c", "import sys; print(sys.version_info[:2] == (3, 10))"],
				capture_output=True,
				text=True,
				timeout=30,
			)
		except (OSError, subprocess.TimeoutExpired):
			continue
		if out.stdout.strip() == "True":
			return cmd
	return None


def missing_compiler() -> str:
	"""nmmo 2.1.2 is published as source with one small C extension, so Linux and macOS need
	a C compiler to install it. Returns how to get one, or "" when one is there."""
	if os.name == "nt" or any(shutil.which(cc) for cc in ("cc", "gcc", "clang")):
		return ""
	if sys.platform == "darwin":
		return "Install Apple's command line tools first:  xcode-select --install"
	return (
		"Install a C compiler first, for example:\n"
		"  Debian/Ubuntu:  sudo apt install build-essential\n"
		"  Fedora:         sudo dnf install gcc\n"
		"  Arch:           sudo pacman -S base-devel"
	)


def main() -> int:
	uv = shutil.which("uv")
	py = venv_python()
	installed = (
		py.exists()
		and subprocess.run([str(py), "-c", "import nmmo"], capture_output=True).returncode == 0
	)
	need = "" if installed else missing_compiler()
	if need:
		print(
			f"error: Neural MMO 2.1 needs a C compiler to install on this system.\n{need}",
			file=sys.stderr,
		)
		return 1
	if not py.exists():
		if uv:
			run([uv, "venv", "--python", "3.10", VENV])
		else:
			base = python310()
			if base is None:
				print(
					"error: Python 3.10 not found. Install uv (https://docs.astral.sh/uv/) and run\n"
					"this again, or install Python 3.10 so `python3.10` (or `py -3.10`) works.",
					file=sys.stderr,
				)
				return 1
			run([*base, "-m", "venv", VENV])
	if uv:
		run([uv, "pip", "install", "--python", py, *PACKAGES])
	else:
		run([py, "-m", "pip", "install", "--upgrade", "pip"])
		run([py, "-m", "pip", "install", *PACKAGES])
	run(
		[
			py,
			"-c",
			"import nmmo, sys; print('ready: Python', sys.version.split()[0], 'nmmo', nmmo.__version__)",
		]
	)
	launcher = (
		"python scripts/build_launcher.py"
		if os.name == "nt"
		else "python3 scripts/build_launcher.py"
	)
	print(f"\nNext: {py} scripts/jev_live.py   (or build the double-click launcher: {launcher})")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
