#!/usr/bin/env python3
"""One-command setup for a fresh clone, on Linux, macOS and Windows.

python scripts/dev_setup.py
python scripts/dev_setup.py --check   # CI, never mutates anything
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def repo_root():
	out = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()
	return Path(out)


def venv_python(root):
	for candidate in (root / ".venv/bin/python", root / ".venv/Scripts/python.exe"):
		if candidate.exists():
			return candidate
	return None


def run(cmd, root, check=True):
	print(f"$ {' '.join(str(c) for c in cmd)}", flush=True)
	return subprocess.run([str(c) for c in cmd], cwd=root, check=check)


def preconditions():
	if sys.version_info < (3, 10):  # noqa: UP036 - runtime guard for a fresh clone
		print("Python 3.10 or newer is required. Found", sys.version, file=sys.stderr)
		return False
	if shutil.which("git") is None:
		print("git is required but not on PATH", file=sys.stderr)
		return False
	return True


def check_mode(root):
	py = venv_python(root)
	if py is None:
		print("No .venv found. Run setup first.", file=sys.stderr)
		return 1
	if run([py, "-m", "pre_commit", "validate-config"], root, check=False).returncode:
		print("Invalid .pre-commit-config.yaml", file=sys.stderr)
		return 1
	if run([py, "scripts/sync_skills.py", "--check"], root, check=False).returncode:
		print("Skill redirects are stale. Run: python scripts/sync_skills.py", file=sys.stderr)
		return 1
	print("Setup config is valid.")
	return 0


def setup(root):
	uv = shutil.which("uv")
	if uv is None:
		print(
			"uv is required. Install it with:\n"
			"  curl -LsSf https://astral.sh/uv/install.sh | sh\n"
			"or see https://docs.astral.sh/uv/getting-started/installation/",
			file=sys.stderr,
		)
		return 1

	if venv_python(root) is None:
		venv_cmd = [uv, "venv", "--python", "3.10"]
		if (root / ".venv").exists():
			venv_cmd.append("--clear")  # a broken venv is worse than a fresh one
		run(venv_cmd, root)
	py = venv_python(root)
	if py is None:
		print("uv did not create a usable venv", file=sys.stderr)
		return 1

	run([uv, "pip", "install", "-e", ".[dev]"], root)
	run(
		[
			py,
			"-m",
			"pre_commit",
			"install",
			"--install-hooks",
			"--hook-type",
			"pre-commit",
			"--hook-type",
			"pre-push",
		],
		root,
	)
	run(["git", "config", "--local", "commit.template", ".gitmessage"], root)
	run([py, "scripts/sync_skills.py"], root)
	if run([py, "scripts/check.py", "--fast"], root, check=False).returncode:
		print("\nSetup installed everything, but the fast gate failed.", file=sys.stderr)
		return 1

	print(
		"\nReady. Remember:\n"
		"  python scripts/check.py --full   before you push\n"
		"  python scripts/dev_setup.py --check\n"
		"  git push is run by the human, never by the agent"
	)
	return 0


if __name__ == "__main__":
	if not preconditions():
		raise SystemExit(1)
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--check", action="store_true")
	args = parser.parse_args()
	root = repo_root()
	raise SystemExit(check_mode(root) if args.check else setup(root))
