#!/usr/bin/env python3
"""Open the live viewer for Jev survivor games (what JevSurvivors.exe runs).

    python scripts/jev_live.py                 # opens http://127.0.0.1:8790 in your browser

Pick offline bot, fake Jev or real Jev on the page and press Start; Pause, Step, speed and
Stop work while it plays. Quit on the page closes it. A real Jev game reads
TYPESAFE_API_KEY from the environment, this repo's .env, or a sibling Jevler2/.env; the
key is never shown or logged.
"""

# ruff: noqa: E402  (the repo root must be on sys.path before first-party imports)
import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from jev_agents.live import DEFAULT_PORT, serve


def main(argv=None) -> int:
	parser = argparse.ArgumentParser(
		description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
	)
	parser.add_argument("--port", type=int, default=DEFAULT_PORT)
	parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
	parser.add_argument(
		"--idle-exit",
		type=float,
		default=0.0,
		help="quit after this many seconds with no open page and no game (the .exe uses 120)",
	)
	args = parser.parse_args(argv)
	if sys.stdout is None or sys.stderr is None:  # started without a console (pythonw)
		log = REPO_ROOT / "runs" / "jev_agents" / "live_viewer.log"
		log.parent.mkdir(parents=True, exist_ok=True)
		sys.stdout = sys.stderr = open(log, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
	logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
	return serve(args.port, open_browser=not args.no_browser, idle_exit=args.idle_exit)


if __name__ == "__main__":
	raise SystemExit(main())
