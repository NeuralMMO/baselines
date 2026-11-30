#!/usr/bin/env python3
"""Smoke test for the live viewer: start it (or attach to one a launcher started), play a
short game through its web API, check what the page would show, and quit it.

    python scripts/smoke_jev_live.py                    # starts scripts/jev_live.py itself
    python scripts/smoke_jev_live.py --attach           # a launcher already started one
    python scripts/smoke_jev_live.py --provider fake    # the System One path, offline

Free: only the offline bot, the fake service or random choices are allowed here. Exits 0
when everything checked out, 1 with the reason otherwise. Used by .github/workflows/jev-agents.yml.
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PORTS = range(8790, 8800)  # jev_agents.live: DEFAULT_PORT and the next PORT_TRIES - 1


def call(port: int, path: str, body: dict | None = None, timeout: float = 5.0) -> dict:
	data = None if body is None else json.dumps(body).encode()
	req = urllib.request.Request(
		f"http://127.0.0.1:{port}{path}", data=data, headers={"Content-Type": "application/json"}
	)
	with urllib.request.urlopen(req, timeout=timeout) as r:
		return json.loads(r.read())


def is_viewer(port: int) -> bool:
	try:
		return "fake" in call(port, "/api/setup", timeout=1).get("providers", {})
	except (OSError, ValueError):
		return False


def find_viewer(deadline: float) -> int:
	while time.time() < deadline:
		for port in PORTS:
			if is_viewer(port):
				return port
		time.sleep(1)
	raise SystemExit("FAIL: no live viewer answered on ports 8790-8799")


def wait_finished(port: int, deadline: float) -> dict:
	last = {}
	while time.time() < deadline:
		last = call(port, "/api/frame?since=0")
		if last["status"] in ("finished", "error"):
			return last
		time.sleep(0.5)
	raise SystemExit(f"FAIL: the game did not finish in time (status {last.get('status')})")


def check(snap: dict, terrain: dict, ticks: int) -> list[str]:
	problems = []
	frame = snap.get("frame") or {}
	if snap["status"] != "finished":
		problems.append(f"status {snap['status']}: {snap.get('message')}")
	if frame.get("tick") != ticks:
		problems.append(f"stopped at tick {frame.get('tick')}, expected {ticks}")
	if len(frame.get("survivors", [])) != 3:
		problems.append("expected 3 survivors in the frame")
	if not frame.get("npcs"):
		problems.append("no creatures in the frame")
	decisions = [f for f in snap.get("feed", []) if f["kind"] == "decision"]
	if not decisions:
		problems.append("no decisions in the feed")
	if any(f.get("error") for f in decisions):
		problems.append(
			"a decision has an error: " + next(f["error"] for f in decisions if f.get("error"))
		)
	rows = terrain.get("rows") or []
	if not rows or len(rows) != len(rows[0]):
		problems.append("the terrain is missing or not square")
	return problems


def main(argv=None) -> int:
	parser = argparse.ArgumentParser(
		description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
	)
	parser.add_argument("--attach", action="store_true", help="use a viewer a launcher started")
	parser.add_argument("--provider", choices=["builtin", "fake", "random"], default="builtin")
	parser.add_argument("--ticks", type=int, default=30)
	parser.add_argument(
		"--timeout", type=float, default=600, help="seconds (the first game makes maps)"
	)
	args = parser.parse_args(argv)
	deadline = time.time() + args.timeout
	proc = None
	problems: list[str] = []
	if not args.attach:
		cmd = [sys.executable, str(REPO / "scripts" / "jev_live.py"), "--no-browser"]
		proc = subprocess.Popen(cmd, cwd=REPO)
	try:
		port = find_viewer(min(deadline, time.time() + 120))
		print(f"viewer on port {port}", flush=True)
		started = call(
			port,
			"/api/start",
			{"provider": args.provider, "ticks": args.ticks, "seed": 3, "speed": 0},
		)
		if not started.get("ok"):
			raise SystemExit(f"FAIL: could not start a game: {started}")
		snap = wait_finished(port, deadline)
		problems += check(snap, call(port, "/api/terrain"), args.ticks)
		decisions = sum(1 for f in snap.get("feed", []) if f["kind"] == "decision")
		print(
			f"game: {snap['status']} at tick {snap['frame'].get('tick')}, {decisions} decisions in the feed"
		)
		call(port, "/api/quit", {})
	finally:
		if proc is not None:
			try:
				proc.wait(timeout=30)
			except subprocess.TimeoutExpired:
				proc.kill()
				problems.append("the viewer did not quit when asked")
	if problems:
		print("FAIL: " + "; ".join(problems))
		return 1
	print("ok")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
