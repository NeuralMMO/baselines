#!/usr/bin/env python3
"""Build the double-click launcher for the live viewer, for the system you run it on.

    python scripts/build_launcher.py            # Windows: build/JevSurvivors.exe
    python3 scripts/build_launcher.py           # macOS:   build/JevSurvivors.app
    python3 scripts/build_launcher.py           # Linux:   build/jev-survivors.sh + .desktop
    python3 scripts/build_launcher.py --install # Linux:   also add it to the applications menu

Every launcher starts .venv's Python with scripts/jev_live.py from this folder, so set up
.venv first (python scripts/setup_jev.py) and keep the launcher in KevlerMMO or
KevlerMMO/build (a shortcut or alias to it works too). build/ is gitignored.

- Windows: a few hundred KB of C (jev_agents/launcher/jev_survivors.c) compiled with zig's C
  compiler: `python -m pip install ziglang` once.
- macOS and Linux: jev_agents/launcher/jev_survivors.sh; macOS wraps it in an .app bundle.
  Build these on the machine that runs them: the files must be executable there, and the
  Linux shortcut holds this folder's absolute path. The .app is not signed; since it is
  built locally, macOS opens it without asking.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "jev_agents" / "launcher"
BUILD = REPO / "build"
NAME = "Jev Survivors"
INFO_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleName</key><string>Jev Survivors</string>
	<key>CFBundleDisplayName</key><string>Jev Survivors</string>
	<key>CFBundleIdentifier</key><string>local.jev-survivors.launcher</string>
	<key>CFBundleExecutable</key><string>JevSurvivors</string>
	<key>CFBundlePackageType</key><string>APPL</string>
	<key>CFBundleVersion</key><string>1</string>
	<key>CFBundleShortVersionString</key><string>1.0</string>
	<key>LSMinimumSystemVersion</key><string>10.13</string>
	<key>LSUIElement</key><true/>
</dict>
</plist>
"""


def shell_script() -> str:
	return (LAUNCHER / "jev_survivors.sh").read_text(encoding="utf-8").replace("\r\n", "\n")


def write_executable(path: Path, text: str) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_bytes(text.encode("utf-8"))
	path.chmod(0o755)


def build_windows() -> Path:
	out = BUILD / "JevSurvivors.exe"
	out.parent.mkdir(parents=True, exist_ok=True)
	cmd = [
		sys.executable, "-m", "ziglang", "cc",
		"-target", "x86_64-windows-gnu",
		"-O2", "-municode", "-Wl,--subsystem,windows",
		str(LAUNCHER / "jev_survivors.c"), "-o", str(out),
		"-luser32",
	]  # fmt: skip
	try:
		subprocess.run(cmd, check=True)
	except subprocess.CalledProcessError as exc:
		raise SystemExit(
			f"error: the build failed ({exc.returncode}); is ziglang installed?\n"
			f"  {sys.executable} -m pip install ziglang"
		) from exc
	for leftover in out.parent.glob("JevSurvivors.pdb"):
		leftover.unlink()
	return out


def build_macos() -> Path:
	app = BUILD / "JevSurvivors.app"
	if app.exists():
		shutil.rmtree(app)
	(app / "Contents" / "Resources").mkdir(parents=True)
	(app / "Contents" / "Info.plist").write_text(INFO_PLIST, encoding="utf-8")
	write_executable(app / "Contents" / "MacOS" / "JevSurvivors", shell_script())
	return app


def desktop_entry(script: Path) -> str:
	return (
		"[Desktop Entry]\n"
		"Type=Application\n"
		f"Name={NAME}\n"
		"Comment=Watch Jev-controlled survivors play Neural MMO, live in the browser\n"
		f'Exec="{script}"\n'
		"Icon=applications-games\n"
		"Terminal=false\n"
		"Categories=Game;\n"
	)


def build_linux(install: bool) -> Path:
	script = BUILD / "jev-survivors.sh"
	write_executable(script, shell_script())
	entry = BUILD / "jev-survivors.desktop"
	write_executable(entry, desktop_entry(script.resolve()))
	if install:
		apps = (
			Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "applications"
		)
		apps.mkdir(parents=True, exist_ok=True)
		shutil.copy2(entry, apps / entry.name)
		print(f"added to the applications menu: {apps / entry.name}")
	return entry


def main(argv=None) -> int:
	parser = argparse.ArgumentParser(
		description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
	)
	here = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
	parser.add_argument("--target", choices=["windows", "macos", "linux"], default=here)
	parser.add_argument(
		"--install", action="store_true", help="Linux: add it to the applications menu"
	)
	args = parser.parse_args(argv)
	if args.target != here:
		print(
			f"note: building the {args.target} launcher on {here}; rebuild it there before use",
			file=sys.stderr,
		)
	out = {"windows": build_windows, "macos": build_macos}.get(
		args.target, lambda: build_linux(args.install)
	)()
	print(f"built {out}")
	if args.target == "macos":
		print("double-click it in Finder (or drag it to the Dock / Applications as an alias)")
	elif args.target == "linux":
		print(
			"double-click it in your file manager (some desktops ask you to allow launching first),"
		)
		print("or run it directly: build/jev-survivors.sh")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
