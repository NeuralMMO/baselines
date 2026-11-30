#!/usr/bin/env python3
"""One definition of 'good' for this repository.

The same script is called by the pre-commit hooks, CI and agents. It finds the
project venv itself so it works even when the venv is not activated.

    python scripts/check.py --fast   # commit-time checks
    python scripts/check.py --full   # push-time checks
    python scripts/check.py --ci     # same as full, used by GitHub Actions
    python scripts/check.py --fix    # apply ruff fixes, then re-check
"""

import argparse
import os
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
	return Path(sys.executable)


def venv_bin(root):
	return venv_python(root).parent


def base_ref(root):
	"""The branch new work is based on, used by diff-cover."""
	for ref in ("origin/2.1", "origin/main", "origin/master"):
		result = subprocess.run(
			["git", "rev-parse", "--verify", ref],
			cwd=root,
			stdout=subprocess.DEVNULL,
			stderr=subprocess.DEVNULL,
		)
		if result.returncode == 0:
			return ref
	return "HEAD~1"


def commands(mode, base):
	"""Return the check commands for a mode. Kept pure for tests."""
	py = "python"
	fast = [
		["ruff", "format", "--check", "."],
		["ruff", "check", "."],
		["tach", "check"],
		[py, "-m", "pytest", "tests/fast", "-q"],
		["detect-secrets-hook", "--baseline", ".secrets.baseline"],
	]
	if mode == "fast":
		return fast
	# Advisory coverage: report changed-line coverage but never block a push.
	coverage = [
		py,
		"-m",
		"pytest",
		"tests/fast",
		"-q",
		"--cov=.",
		"--cov-report=xml:coverage.xml",
	]
	return [
		*fast,
		coverage,
		["diff-cover", "coverage.xml", "--compare-branch", base],
	]


def run_all(mode, root, fix=False):
	env = os.environ.copy()
	env["PATH"] = str(venv_bin(root)) + os.pathsep + env["PATH"]
	py = str(venv_python(root))

	if fix:
		for cmd in (["ruff", "check", "--fix", "."], ["ruff", "format", "."]):
			subprocess.run(cmd, cwd=root, env=env, check=True)

	failed = []
	for cmd in commands(mode, base_ref(root)):
		resolved = [py, "-m", "pytest", *cmd[3:]] if cmd[0] == "python" else cmd
		if cmd[0] == "detect-secrets-hook":
			tracked = subprocess.check_output(
				[
					"git",
					"ls-files",
					"*.py",
					"*.toml",
					"*.yaml",
					"*.yml",
					"*.md",
					"*.json",
				],
				cwd=root,
				text=True,
			).split()
			resolved = [*cmd, *tracked]
		print(f"\n$ {' '.join(resolved)}", flush=True)
		result = subprocess.run(resolved, cwd=root, env=env)
		if result.returncode != 0:
			failed.append(" ".join(resolved))

	if failed:
		print("\nFAILED CHECKS:", file=sys.stderr)
		for cmd in failed:
			print(f"  {cmd}", file=sys.stderr)
		return 1
	print("\nAll checks passed.")
	return 0


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--fast", action="store_true")
	parser.add_argument("--full", action="store_true")
	parser.add_argument("--ci", action="store_true")
	parser.add_argument("--fix", action="store_true")
	args = parser.parse_args()

	mode = "ci" if args.ci else ("full" if args.full else "fast")
	return run_all(mode, repo_root(), fix=args.fix)


if __name__ == "__main__":
	raise SystemExit(main())
