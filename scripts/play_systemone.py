#!/usr/bin/env python3
"""Play Neural MMO with a System One decision model such as Jev.

One request per agent per tick: the state is the compiled observation, the
questions are the legal menu, and the answers are composed back into an
``env.step`` action. Agents are queried concurrently, so a tick costs one round
trip of wall time rather than one per agent.

    python scripts/play_systemone.py --agents 8 --ticks 100
    python scripts/play_systemone.py --dry-run --show-state   # no API, no key

Every agent-tick is written to a JSONL log with the action, the answer
confidence, the reward and the token counts, so a bad decision can be inspected
later without paying for it again. The API key is read from ``TYPESAFE_API_KEY``
and never appears in the log.
"""

# ruff: noqa: E402  (the repo root must be on sys.path before first-party imports)
import argparse
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
	sys.path.insert(0, str(REPO_ROOT))

from llm_harness.actions import fallback
from llm_harness.adapter import snapshot
from llm_harness.debug_view import DEFAULT_PORT, DebugView
from llm_harness.env import DEFAULT_TASK_TEXT, make_env, make_tasks, record_replay, save_replay
from llm_harness.frame import build_frame
from llm_harness.perception import to_state
from llm_harness.policy import Decision, SystemOnePolicy
from llm_harness.questions import build_questions
from llm_harness.systemone import DEFAULT_MODEL, Response, SystemOneClient, SystemOneError


class FakeClient:
	"""Deterministic stand-in for ``--dry-run``: a random legal criterion per question.

	Each answer is drawn from its own RNG seeded by the question's content, so
	the sequence is independent of thread scheduling and of how many questions
	earlier calls happened to ask.
	"""

	def __init__(self, seed: int = 0) -> None:
		self.seed = seed

	def system_one(self, state: dict, questions: dict[str, dict]) -> Response:
		answers = {}
		for name, question in questions.items():
			criteria = sorted(question.get("criteria") or {})
			if question.get("type") == "choice" and criteria:
				digest = hashlib.sha256(
					json.dumps(
						{"seed": self.seed, "name": name, "question": question}, sort_keys=True
					).encode()
				).hexdigest()
				rng = random.Random(digest)
				answers[name] = {
					"type": "choice",
					"choice": rng.choice(criteria),
					"confidence": 1.0,
				}
		return Response(model="fake", answers=answers)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--agents", type=int, default=8)
	parser.add_argument("--ticks", type=int, default=100)
	parser.add_argument("--seed", type=int, default=1)
	parser.add_argument("--map-id", type=int, default=7)
	parser.add_argument("--task-text", default=DEFAULT_TASK_TEXT)
	parser.add_argument("--model", default=DEFAULT_MODEL)
	parser.add_argument("--retries", type=int, default=3)
	parser.add_argument("--concurrency", type=int, default=8)
	parser.add_argument(
		"--input-price-per-million",
		type=float,
		default=0.042,
		help="USD per million input tokens, for the cost estimate",
	)
	parser.add_argument(
		"--out", default=None, help="JSONL log path; default runs/systemone-<ts>.jsonl"
	)
	parser.add_argument("--dry-run", action="store_true", help="no API call, no key needed")
	parser.add_argument("--no-rules", action="store_true", help="disable the survival rules")
	parser.add_argument(
		"--show-state", action="store_true", help="print the first state and questions"
	)
	parser.add_argument(
		"--replay",
		action="store_true",
		help="record the episode for the web viewer (runs/*.replay.lzma)",
	)
	parser.add_argument(
		"--debug",
		action="store_true",
		help=f"serve a live debug view on 127.0.0.1:{DEFAULT_PORT}",
	)
	parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="debug view port")
	parser.add_argument(
		"--no-hold",
		action="store_true",
		help="with --debug, exit at the end of the episode instead of keeping the view up",
	)
	return parser.parse_args()


def safe_act(policy: SystemOnePolicy, snap) -> Decision:
	"""One agent's decision, with an API failure turned into a logged fallback."""
	try:
		return policy.act(snap)
	except SystemOneError as exc:
		return Decision(action=fallback(snap.options), source="error", error=str(exc))


def default_out() -> Path:
	stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
	return REPO_ROOT / "runs" / f"systemone-{stamp}.jsonl"


def percentile(values: list[float], fraction: float) -> float:
	if not values:
		return 0.0
	ordered = sorted(values)
	return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]


def main() -> int:
	args = parse_args()
	env = make_env(args.agents, args.ticks, seed=args.seed)
	obs, _info = env.reset(seed=args.seed, map_id=args.map_id, make_task_fn=lambda: make_tasks(env))

	if args.dry_run:
		client = FakeClient(args.seed)
	else:
		try:
			client = SystemOneClient(model=args.model, max_retries=args.retries)
		except SystemOneError as exc:
			print(f"error: {exc}", file=sys.stderr)
			return 2

	policy = SystemOnePolicy(client, use_rules=not args.no_rules)

	out_path = Path(args.out) if args.out else default_out()
	out_path.parent.mkdir(parents=True, exist_ok=True)
	out = out_path.open("w")

	# The recorder holds every frame in memory until the episode ends.
	replay = record_replay(env) if args.replay else None

	view = DebugView(port=args.port) if args.debug else None
	if view is not None:
		print(f"debug view: {view.start()}", flush=True)

	sources: dict[str, int] = {}
	input_tokens = 0
	output_tokens = 0
	latencies: list[float] = []
	total_reward = 0.0
	deaths = 0
	truncations = 0
	ticks = 0
	shown = False

	with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool, out:
		for _ in range(args.ticks):
			if view is not None:
				view.wait_for_go()
			alive = list(env.agents)
			if not alive:
				break

			snaps = [snapshot(env, agent_id, obs, task_text=args.task_text) for agent_id in alive]
			if args.show_state and not shown:
				print(json.dumps(to_state(snaps[0]), indent=2))
				print(json.dumps(build_questions(snaps[0]), indent=2))
				shown = True

			decisions = list(pool.map(lambda snap: safe_act(policy, snap), snaps))
			actions = {
				agent_id: decision.action
				for agent_id, decision in zip(alive, decisions, strict=True)
			}

			obs, rewards, terminated, truncated, _info = env.step(actions)
			ticks += 1

			for agent_id, decision in zip(alive, decisions, strict=True):
				response = decision.response
				sources[decision.source] = sources.get(decision.source, 0) + 1
				if response is not None:
					input_tokens += response.input_tokens
					output_tokens += response.output_tokens
					latencies.append(response.latency_ms)
				total_reward += rewards.get(agent_id, 0.0)
				deaths += int(bool(terminated.get(agent_id)))
				truncations += int(bool(truncated.get(agent_id)))
				out.write(
					json.dumps(
						{
							"tick": ticks,
							"agent": int(agent_id),
							"source": decision.source,
							"option": decision.option_id,
							"action": decision.action,
							"confidence": decision.confidence,
							"model": response.model if response else None,
							"input_tokens": response.input_tokens if response else 0,
							"output_tokens": response.output_tokens if response else 0,
							"latency_ms": round(response.latency_ms, 1) if response else None,
							"reward": round(float(rewards.get(agent_id, 0.0)), 4),
							"terminated": bool(terminated.get(agent_id)),
							"error": decision.error,
						}
					)
					+ "\n"
				)

			if view is not None:
				view.publish(
					[
						build_frame(snap, decision)
						for snap, decision in zip(snaps, decisions, strict=True)
					]
				)

	calls = sources.get("model", 0)
	cost = input_tokens / 1_000_000 * args.input_price_per_million
	print(f"{ticks} ticks, {len(env.agents)} agents alive at the end")
	print(f"deaths {deaths}, truncations {truncations}, total reward {total_reward:.2f}")
	print("sources: " + ", ".join(f"{name} {count}" for name, count in sorted(sources.items())))
	print(
		f"calls {calls}, input tokens {input_tokens:,}, output tokens {output_tokens:,}, "
		f"estimated input cost ${cost:.4f}"
	)
	if latencies:
		print(
			f"latency p50 {median(latencies):.0f} ms, p95 {percentile(latencies, 0.95):.0f} ms, "
			f"max {max(latencies):.0f} ms"
		)
	print(f"log {out_path}")
	if replay is not None:
		replay_path = save_replay(replay, out_path.with_suffix(""))
		print(
			f"replay {replay_path} ({replay_path.stat().st_size / 1024:.0f} KB, {len(replay)} frames)"
		)
		print("watch it at https://kywch.github.io/nmmo-client/ -> upload a json / lzma file")
	if view is not None:
		view.finish()
		if args.no_hold:
			view.close()
		else:
			print("view stays up; press Ctrl-C to stop it")
			try:
				while True:
					time.sleep(1)
			except KeyboardInterrupt:
				view.close()
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
