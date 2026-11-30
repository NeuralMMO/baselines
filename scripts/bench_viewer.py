#!/usr/bin/env python3
"""Local reader for Jev survivor benchmark runs (like Jevler2's benchmark/viewer).

A batch is a folder under ``data/benchmarks/`` (or ``--root``); every
``session_*.jsonl`` inside it, at any depth, is one run written by
``scripts/play_jev_agents.py --log-dir <batch folder>``. An optional ``batch.json``
in the folder adds ``{"title": ..., "notes": ...}``.

    python scripts/bench_viewer.py            # then open http://127.0.0.1:8766
    python scripts/bench_viewer.py --root path/to/batches --port 8770

Standard library only; binds to 127.0.0.1. Reads logs, never writes them.
"""

import argparse
import contextlib
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[1]
PAGE = REPO / "jev_agents" / "viewer" / "index.html"
DEFAULT_ROOT = REPO / "data" / "benchmarks"
DEFAULT_PORT = 8766
FIT_HIGH = 1.8  # the fit_threshold in config/jev_agents.json: "personality-driven"
FIT_MEDIUM = 1.0  # "neutral: most people would do the same"
COMPOUND = ("go_to", "give_gold", "request_help", "trade_menu", "decline_help")

_lock = threading.Lock()
_runs: dict = {}  # path -> (mtime, parsed run)
ROOT = DEFAULT_ROOT


# ---------------------------------------------------------------------- parsing
def action_kind(option_id: str) -> str:
	for prefix in COMPOUND:
		if option_id.startswith(prefix):
			return prefix
	return option_id.split("_")[0] if option_id else "(none)"


def fit_summary(values: list) -> dict | None:
	scored = [float(v) for v in values if isinstance(v, (int, float)) and v >= 0]
	if not scored:
		return None
	n = len(scored)
	high = sum(v >= FIT_HIGH for v in scored)
	medium = sum(FIT_MEDIUM <= v < FIT_HIGH for v in scored)
	return {
		"n": n,
		"mean": round(sum(scored) / n, 3),
		"high": round(100 * high / n, 1),
		"medium": round(100 * medium / n, 1),
		"low": round(100 * (n - high - medium) / n, 1),
	}


def pearson(pairs: list) -> float | None:
	if len(pairs) < 3:
		return None
	xs, ys = zip(*pairs, strict=True)
	mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
	sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
	sy = math.sqrt(sum((y - my) ** 2 for y in ys))
	if sx == 0 or sy == 0:
		return None
	return round(sum((x - mx) * (y - my) for x, y in pairs) / (sx * sy), 3)


def median(values: list) -> float | None:
	if not values:
		return None
	s = sorted(values)
	mid = len(s) // 2
	return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def _read_lines(path: Path) -> list:
	rows = []
	for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
		if not line.strip():
			continue
		try:
			rows.append(json.loads(line))
		except json.JSONDecodeError:
			continue  # a run still being written can end mid-line
	return rows


def parse_run(path: Path) -> dict:
	"""One session file, reduced to what the index and the run list need."""
	rows = _read_lines(path)
	session = next((r for r in rows if r.get("kind") == "session"), {})
	end = next((r for r in rows if r.get("kind") == "episode_end"), None)
	decisions = [r for r in rows if r.get("kind") == "decision"]
	cfg = session.get("config", {})
	provider = session.get("provider", {})
	adapter = provider.get("adapter", "?")
	if adapter == "systemone" and provider.get("fake"):
		adapter = "fake"
	actions: dict = {}
	by_person: dict = {}
	for d in decisions:
		kind = action_kind(str(d.get("chosen", "")))
		actions[kind] = actions.get(kind, 0) + 1
		p = by_person.setdefault(
			d.get("personality") or "none", {"actions": {}, "fits": [], "n": 0}
		)
		p["n"] += 1
		p["actions"][kind] = p["actions"].get(kind, 0) + 1
		p["fits"].append(d.get("fit_score", -1))
	survivors = (end or {}).get("survivors", [])
	alive_by_person: dict = {}
	for s in survivors:
		a = alive_by_person.setdefault(s.get("personality") or "none", [0, 0])
		a[0] += int(bool(s.get("alive")))
		a[1] += 1
	danger = [
		(float(d["danger"]), float(d["true_danger"]["score"]))
		for d in decisions
		if isinstance(d.get("danger"), (int, float))
		and d["danger"] >= 0
		and isinstance(d.get("true_danger"), dict)
	]
	latencies = [
		float(d["latency_ms"])
		for d in decisions
		if d.get("adapter") in ("systemone",) and d.get("latency_ms")
	]
	return {
		"file": path,
		"scenario": str(cfg.get("scenario") or "free play"),
		"seed": cfg.get("seed"),
		"model": provider.get("model", "") if adapter in ("systemone", "fake") else adapter,
		"adapter": adapter,
		"mode": cfg.get("decision_mode", ""),
		"reflection": cfg.get("reflection", ""),
		"goal": (end or {}).get("goal") or cfg.get("goal_text", ""),
		"finished": end is not None,
		"ticks": (end or {}).get("tick", max((d.get("tick", 0) for d in decisions), default=0)),
		"goal_done": float((end or {}).get("goal_done", 0.0)),
		"goal_progress": (end or {}).get("goal_progress", ""),
		"alive": (end or {}).get("alive"),
		"roster": session.get("roster", []),
		"survivors": len(survivors) or len(session.get("roster", [])),
		"decisions": len(decisions),
		"valid": sum(bool(d.get("valid")) for d in decisions),
		"errors": sum(
			bool(d.get("error")) and "no longer valid" not in d["error"] for d in decisions
		),
		"invalid": sum("no longer valid" in (d.get("error") or "") for d in decisions),
		"first_error": next((d["error"] for d in decisions if d.get("error")), ""),
		"fallback": sum(bool(d.get("budget_fallback")) for d in decisions),
		"cost": float((end or {}).get("api_spent_usd", 0.0)),
		"tokens": int((end or {}).get("api_input_tokens", 0)),
		"latencies": latencies,
		"actions": actions,
		"fits": [d.get("fit_score", -1) for d in decisions],
		"danger": danger,
		"people": by_person,
		"alive_by_person": alive_by_person,
	}


def get_run(path: Path) -> dict:
	mtime = path.stat().st_mtime
	with _lock:
		hit = _runs.get(path)
		if hit and hit[0] == mtime:
			return hit[1]
	run = parse_run(path)
	with _lock:
		_runs[path] = (mtime, run)
	return run


# ---------------------------------------------------------------------- index
def batch_dirs() -> list[Path]:
	if not ROOT.exists():
		return []
	found = {p.parent for p in ROOT.rglob("session_*.jsonl")}
	batches = set()
	for folder in found:
		rel = folder.relative_to(ROOT)
		batches.add(ROOT / rel.parts[0] if rel.parts else ROOT)
	return sorted(batches)


def batch_id(folder: Path) -> str:
	return folder.relative_to(ROOT).as_posix() or "."


def batch_runs(folder: Path) -> list[dict]:
	return [get_run(p) for p in sorted(folder.rglob("session_*.jsonl"))]


def cell(runs: list[dict]) -> dict:
	"""One scenario in one batch."""
	n = len(runs)
	survivors = sum(r["survivors"] for r in runs) or 1
	decisions = sum(r["decisions"] for r in runs)
	latencies = [x for r in runs for x in r["latencies"]]
	return {
		"runs": n,
		"goal_rate": round(100 * sum(r["goal_done"] >= 1.0 for r in runs) / n, 1),
		"goal_mean": round(100 * sum(r["goal_done"] for r in runs) / n, 1),
		"alive_rate": round(100 * sum(r["alive"] or 0 for r in runs) / survivors, 1),
		"ticks": round(sum(r["ticks"] for r in runs) / n, 1),
		"decisions": decisions,
		"valid_rate": round(100 * sum(r["valid"] for r in runs) / decisions, 1)
		if decisions
		else None,
		"errors": sum(r["errors"] for r in runs),
		"invalid": sum(r["invalid"] for r in runs),
		"fallback": sum(r["fallback"] for r in runs),
		"cost": round(sum(r["cost"] for r in runs), 5),
		"latency_p50": median(latencies),
		"fit": fit_summary([f for r in runs for f in r["fits"]]),
		"danger_r": pearson([p for r in runs for p in r["danger"]]),
		"unfinished": sum(not r["finished"] for r in runs),
	}


def people_rows(runs: list[dict]) -> dict:
	out: dict = {}
	for r in runs:
		for name, p in r["people"].items():
			row = out.setdefault(name, {"n": 0, "actions": {}, "fits": [], "alive": [0, 0]})
			row["n"] += p["n"]
			row["fits"] += p["fits"]
			for k, v in p["actions"].items():
				row["actions"][k] = row["actions"].get(k, 0) + v
		for name, (alive, total) in r["alive_by_person"].items():
			row = out.setdefault(name, {"n": 0, "actions": {}, "fits": [], "alive": [0, 0]})
			row["alive"][0] += alive
			row["alive"][1] += total
	return {
		name: {
			"decisions": row["n"],
			"actions": row["actions"],
			"fit": fit_summary(row["fits"]),
			"alive_rate": round(100 * row["alive"][0] / row["alive"][1], 1)
			if row["alive"][1]
			else None,
		}
		for name, row in out.items()
	}


def batch_info(folder: Path) -> dict:
	runs = batch_runs(folder)
	meta = {}
	if (folder / "batch.json").exists():
		try:
			meta = json.loads((folder / "batch.json").read_text(encoding="utf-8"))
		except json.JSONDecodeError:
			meta = {}
	scenarios: dict = {}
	for r in runs:
		scenarios.setdefault(r["scenario"], []).append(r)
	return {
		"id": batch_id(folder),
		"title": meta.get("title") or folder.name,
		"notes": meta.get("notes", ""),
		"runs": len(runs),
		"models": sorted({r["model"] or r["adapter"] for r in runs}),
		"adapters": sorted({r["adapter"] for r in runs}),
		"modes": sorted({r["mode"] for r in runs if r["mode"]}),
		"personalities": sorted(
			{p.get("personality") or "none" for r in runs for p in r["roster"]}
		),
		"seeds": sorted({r["seed"] for r in runs if r["seed"] is not None}),
		"scenarios": [
			dict(cell(rs), scenario=name, goal=rs[0]["goal"])
			for name, rs in sorted(scenarios.items())
		],
		"people": people_rows(runs),
		"newest": max((r["file"].stat().st_mtime for r in runs), default=0),
	}


def index() -> dict:
	return {
		"root": str(ROOT),
		"fit_high": FIT_HIGH,
		"fit_medium": FIT_MEDIUM,
		"batches": [batch_info(f) for f in batch_dirs()],
	}


def _find_batch(bid: str) -> Path | None:
	for folder in batch_dirs():
		if batch_id(folder) == bid:
			return folder
	return None


def run_list(bid: str, scenario: str) -> list[dict]:
	folder = _find_batch(bid)
	if folder is None:
		return []
	out = []
	for r in batch_runs(folder):
		if scenario and r["scenario"] != scenario:
			continue
		out.append(
			{
				"batch": bid,
				"run": r["file"].relative_to(folder).as_posix(),
				"scenario": r["scenario"],
				"seed": r["seed"],
				"model": r["model"],
				"ticks": r["ticks"],
				"finished": r["finished"],
				"goal_done": r["goal_done"],
				"goal_progress": r["goal_progress"],
				"alive": r["alive"],
				"survivors": r["survivors"],
				"roster": r["roster"],
				"decisions": r["decisions"],
				"errors": r["errors"],
				"invalid": r["invalid"],
				"first_error": r["first_error"],
				"cost": r["cost"],
				"actions": r["actions"],
				"fit": fit_summary(r["fits"]),
			}
		)
	return out


def _run_path(bid: str, run: str) -> Path | None:
	folder = _find_batch(bid)
	if folder is None:
		return None
	path = (folder / run).resolve()
	if folder.resolve() not in path.parents or not path.name.startswith("session_"):
		return None  # nothing outside the batch folder is served
	return path if path.exists() else None


def _top(probs: dict, limit: int = 3) -> list:
	try:
		items = sorted(((k, float(v)) for k, v in (probs or {}).items()), key=lambda x: -x[1])
	except (TypeError, ValueError):
		return []
	return [[k, round(v, 3)] for k, v in items[:limit]]


def load_log(bid: str, run: str) -> dict:
	path = _run_path(bid, run)
	if path is None:
		return {"error": "no such run"}
	rows = _read_lines(path)
	session = next((r for r in rows if r.get("kind") == "session"), {})
	end = next((r for r in rows if r.get("kind") == "episode_end"), {})
	names = {p["character"]: p["name"] for p in session.get("roster", [])}
	entries = []
	for n, r in enumerate(rows):
		kind = r.get("kind")
		if kind == "decision":
			refl = r.get("reflection") or {}
			truth = r.get("true_danger") or {}
			entries.append(
				{
					"n": n,
					"kind": kind,
					"tick": r.get("tick"),
					"character": r.get("character", ""),
					"personality": r.get("personality", ""),
					"menu": r.get("menu", ""),
					"trigger": r.get("trigger", ""),
					"chosen": r.get("chosen", ""),
					"chosen_desc": r.get("chosen_desc", ""),
					"kind_action": action_kind(str(r.get("chosen", ""))),
					"hp": r.get("hp"),
					"food": r.get("food"),
					"water": r.get("water"),
					"danger": r.get("danger"),
					"true_danger": truth.get("score"),
					"fit": r.get("fit_score") if (r.get("fit_score") or -1) >= 0 else None,
					"fit_of": (r.get("fit_of") or {}).get("chosen", ""),
					"top": _top(r.get("probs")),
					"adapter": r.get("adapter", ""),
					"fallback": bool(r.get("budget_fallback")),
					"reflected": bool(refl.get("changed")),
					"latency_ms": r.get("latency_ms"),
					"error": r.get("error", ""),
				}
			)
		elif kind in ("event", "fit"):
			text = r.get("text") or f"closing fit {r.get('fit_score')}"
			entries.append(
				{
					"n": n,
					"kind": "event",
					"tick": r.get("tick"),
					"character": r.get("character", ""),
					"text": text,
				}
			)
	return {
		"batch": bid,
		"run": run,
		"title": f"{bid} / {Path(run).stem}",
		"seed": session.get("config", {}).get("seed"),
		"roster": session.get("roster", []),
		"names": names,
		"episode": {
			k: end.get(k) for k in ("tick", "goal_progress", "goal_done", "alive", "api_spent_usd")
		},
		"entries": entries,
	}


def load_entry(bid: str, run: str, n: int) -> dict:
	path = _run_path(bid, run)
	if path is None:
		return {"error": "no such run"}
	rows = _read_lines(path)
	if not 0 <= n < len(rows):
		return {"error": "no such entry"}
	r = rows[n]
	return {
		"state": r.get("state", ""),
		"options": r.get("options", []),
		"probs": r.get("probs", {}),
		"reflection": r.get("reflection", {}),
		"usage": r.get("usage", {}),
	}


# ---------------------------------------------------------------------- server
class Handler(BaseHTTPRequestHandler):
	def log_message(self, fmt, *args):
		pass

	def _send(self, code: int, body: bytes, content_type: str) -> None:
		self.send_response(code)
		self.send_header("Content-Type", content_type)
		self.send_header("Content-Length", str(len(body)))
		self.send_header("Cache-Control", "no-store")
		self.end_headers()
		self.wfile.write(body)

	def _json(self, payload, code: int = 200) -> None:
		self._send(code, json.dumps(payload).encode("utf-8"), "application/json")

	def do_GET(self):
		url = urlparse(self.path)
		q = {k: v[0] for k, v in parse_qs(url.query).items()}
		if url.path in ("/", "/index.html"):
			self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
		elif url.path == "/api/index":
			self._json(index())
		elif url.path == "/api/runs":
			self._json({"runs": run_list(q.get("batch", ""), q.get("scenario", ""))})
		elif url.path == "/api/log":
			self._json(load_log(q.get("batch", ""), q.get("run", "")))
		elif url.path == "/api/entry":
			self._json(load_entry(q.get("batch", ""), q.get("run", ""), int(q.get("n", -1))))
		else:
			self._json({"error": "not found"}, 404)


def main() -> int:
	global ROOT
	parser = argparse.ArgumentParser(
		description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
	)
	parser.add_argument("--root", default=str(DEFAULT_ROOT), help="folder of batch folders")
	parser.add_argument("--port", type=int, default=DEFAULT_PORT)
	args = parser.parse_args()
	ROOT = Path(args.root).resolve()
	server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
	print(f"benchmark reader: http://127.0.0.1:{args.port}  (reading {ROOT})", flush=True)
	with contextlib.suppress(KeyboardInterrupt):
		server.serve_forever()
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
