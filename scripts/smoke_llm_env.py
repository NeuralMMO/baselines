#!/usr/bin/env python3
"""Milestone 0: prove the environment contract works on CPU.

Runs a short episode with random legal actions, exercises the snapshot adapter,
the state compiler and the question builder, and checks the observation shapes.
No GPU, no API key and no network.

    python scripts/smoke_llm_env.py --show-prompt
    python scripts/smoke_llm_env.py --show-state
"""

# ruff: noqa: E402  (the repo root must be on sys.path before first-party imports)
import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from llm_harness.actions import action_for
from llm_harness.adapter import snapshot
from llm_harness.env import DEFAULT_TASK_TEXT, make_env, make_tasks
from llm_harness.perception import render_prompt, to_state
from llm_harness.questions import build_questions


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--agents", type=int, default=8)
	parser.add_argument("--ticks", type=int, default=100)
	parser.add_argument("--seed", type=int, default=1)
	parser.add_argument("--map-id", type=int, default=7)
	parser.add_argument("--show-prompt", action="store_true")
	parser.add_argument("--show-state", action="store_true")
	return parser.parse_args()


def check_shapes(obs: dict, agents: int) -> None:
	assert len(obs) == agents, f"expected {agents} observations, got {len(obs)}"
	first = obs[next(iter(obs))]
	assert first["Tile"].shape == (225, 3), first["Tile"].shape
	assert first["Entity"].shape == (100, 31), first["Entity"].shape
	assert first["Inventory"].shape == (12, 16), first["Inventory"].shape
	assert first["Market"].shape == (384, 16), first["Market"].shape
	assert first["ActionTargets"]["Move"]["Direction"].shape == (5,)
	assert first["ActionTargets"]["Attack"]["Target"].shape == (101,)


def main() -> int:
	args = parse_args()
	env = make_env(args.agents, args.ticks, seed=args.seed)
	obs, _info = env.reset(seed=args.seed, map_id=args.map_id, make_task_fn=lambda: make_tasks(env))
	check_shapes(obs, args.agents)

	rng = random.Random(args.seed)
	printed = False
	ticks = 0
	deaths = 0
	truncations = 0
	total_reward = 0.0
	for _ in range(args.ticks):
		alive = list(env.agents)
		if not alive:
			break

		actions = {}
		for agent_id in alive:
			snap = snapshot(env, agent_id, obs, task_text=DEFAULT_TASK_TEXT)
			if not printed:
				prompt = render_prompt(snap)
				assert "Neural MMO" in prompt and "Legal actions" in prompt
				if args.show_prompt:
					print(prompt)
				if args.show_state:
					print(json.dumps(to_state(snap), indent=2))
					print(json.dumps(build_questions(snap), indent=2))
				printed = True
			actions[agent_id] = action_for(rng.choice(snap.options)) if snap.options else {}

		obs, rewards, terminated, truncated, _info = env.step(actions)
		total_reward += sum(rewards.values())
		deaths += sum(bool(value) for value in terminated.values())
		truncations += sum(bool(value) for value in truncated.values())
		ticks += 1

	print(
		f"OK: {ticks} ticks, {deaths} deaths, {truncations} truncations, "
		f"total reward {total_reward:.2f}"
	)
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
