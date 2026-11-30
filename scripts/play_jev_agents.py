#!/usr/bin/env python3
"""Play Neural MMO 2.1 with Jev-controlled survivors (Jevler2's survivor role).

    python scripts/play_jev_agents.py                         # offline bot, free
    python scripts/play_jev_agents.py --provider fake         # the System One path, offline
    python scripts/play_jev_agents.py --provider systemone --ticks 300   # Jev, capped at $0.25
    python scripts/play_jev_agents.py --live                  # watch it live in the browser

Every decision, event and the episode summary go to runs/jev_agents/session_*.jsonl with
Jevler2's field names. The API key is read from TYPESAFE_API_KEY (or --env-file) and is
never logged or printed.
"""

# ruff: noqa: E402  (the repo root must be on sys.path before first-party imports)
import argparse
import json
import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from jev_agents import config as config_mod


def parse_args(argv=None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
	)
	parser.add_argument(
		"--provider", choices=["builtin", "random", "fake", "systemone"], default=None
	)
	parser.add_argument("--ticks", type=int, default=None)
	parser.add_argument("--seed", type=int, default=None)
	parser.add_argument("--budget", type=float, default=None, help="API budget in USD")
	parser.add_argument(
		"--config", default=None, help="JSON file layered over config/jev_agents.json"
	)
	parser.add_argument("--set", action="append", default=[], help="key=value (dots for nesting)")
	parser.add_argument("--env-file", default=None, help="KEY=VALUE file with TYPESAFE_API_KEY")
	parser.add_argument("--log-dir", default=None)
	parser.add_argument("--every", type=int, default=100, help="print a status line every N ticks")
	parser.add_argument(
		"--live",
		action="store_true",
		help="watch it in the browser in real time (opens the live viewer; Quit there to end)",
	)
	parser.add_argument(
		"--speed", type=float, default=6.0, help="--live: ticks per second, 0 = max"
	)
	parser.add_argument(
		"--replay",
		action="store_true",
		help="also save <log>.replay.lzma for https://kywch.github.io/nmmo-client/",
	)
	return parser.parse_args(argv)


def build_config(args) -> dict:
	cfg = config_mod.load(args.config, args.set)
	if args.provider == "fake":
		cfg["provider"].update(adapter="systemone", fake=True)
	elif args.provider:
		cfg["provider"].update(adapter=args.provider, fake=False)
	for key, value in (
		("episode_ticks", args.ticks),
		("seed", args.seed),
		("api_budget_usd", args.budget),
	):
		if value is not None:
			cfg[key] = value
	if args.log_dir:
		cfg["log_dir"] = args.log_dir
	return cfg


def check_key(cfg: dict) -> str:
	p = cfg["provider"]
	if p["adapter"] != "systemone" or p.get("fake"):
		return ""
	if p.get("api_key") or os.environ.get(p.get("api_key_env", "TYPESAFE_API_KEY")):
		return ""
	return "no API key: set TYPESAFE_API_KEY or pass --env-file (or use --provider builtin / fake)"


def status(world) -> str:
	b = world.board
	alive = ", ".join(
		f"{s.display_name} hp{s.hp} f{s.me.food} w{s.me.water}"
		if s.alive
		else f"{s.display_name} dead"
		for s in b.survivors
	)
	return f"tick {world.tick}: {alive} | goal {b.goal_progress or '-'} | ${b.api_spent_usd():.4f}"


def main(argv=None) -> int:
	args = parse_args(argv)
	if args.env_file:
		config_mod.load_env_file(args.env_file)
	cfg = build_config(args)
	problem = check_key(cfg)
	if problem:
		print(f"error: {problem}", file=sys.stderr)
		return 2
	if args.live:
		from jev_agents.live import serve

		adapter = cfg["provider"]["adapter"]
		shown = "fake" if cfg["provider"].get("fake") else adapter
		settings = {
			"provider": shown,
			"ticks": cfg["episode_ticks"],
			"seed": cfg["seed"],
			"decision_mode": cfg["decision_mode"],
			"budget": cfg["api_budget_usd"],
			"speed": args.speed,
		}
		logging.basicConfig(level=logging.INFO, format="%(message)s")
		return serve(start=settings, start_config=cfg)
	from jev_agents.world import World

	world = World(cfg)
	replay = None
	if args.replay:
		from llm_harness.env import record_replay

		replay = record_replay(world.env)  # every frame stays in memory until the end
	roster = ", ".join(f"{s.display_name} ({s.personality_label})" for s in world.board.survivors)
	print(
		f"{cfg['provider']['adapter']}{' (fake)' if cfg['provider'].get('fake') else ''}: {roster}"
	)

	def on_tick(w):
		if args.every and w.tick % args.every == 0:
			print(status(w), flush=True)

	summary = world.run(on_tick=on_tick)
	print(json.dumps(summary, indent=1))
	print(f"log {world.log.path}")
	if replay is not None:
		from llm_harness.env import save_replay

		path = save_replay(replay, world.log.path.with_suffix(""))
		print(f"replay {path} ({path.stat().st_size / 1024:.0f} KB)")
		print("watch it at https://kywch.github.io/nmmo-client/ -> upload a json / lzma file")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
