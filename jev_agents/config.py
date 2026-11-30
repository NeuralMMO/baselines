"""Settings: ``config/jev_agents.json``, overlaid by an optional JSON file and ``--set k=v``."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "config" / "jev_agents.json"
PERSONALITIES = ROOT / "config" / "personalities.json"


def _merge(base: dict, over: dict) -> dict:
	out = dict(base)
	for k, v in over.items():
		if isinstance(v, dict) and isinstance(out.get(k), dict):
			out[k] = _merge(out[k], v)
		else:
			out[k] = v
	return out


def _parse_value(text: str):
	try:
		return json.loads(text)
	except json.JSONDecodeError:
		return text


def load(path: str | None = None, sets: list[str] | None = None) -> dict:
	cfg = json.loads(DEFAULT.read_text(encoding="utf-8"))
	if path:
		cfg = _merge(cfg, json.loads(Path(path).read_text(encoding="utf-8")))
	for item in sets or []:
		key, _, val = item.partition("=")
		node = cfg
		parts = key.split(".")
		for p in parts[:-1]:
			node = node.setdefault(p, {})
		node[parts[-1]] = _parse_value(val)
	return cfg


def personalities() -> dict:
	return json.loads(PERSONALITIES.read_text(encoding="utf-8"))


def load_env_file(path: str) -> None:
	"""KEY=VALUE lines into os.environ without overriding it (values are never printed)."""
	p = Path(path)
	if not p.exists():
		return
	for line in p.read_text(encoding="utf-8").splitlines():
		line = line.strip()
		if not line or line.startswith("#") or "=" not in line:
			continue
		k, _, v = line.partition("=")
		k = k.strip().removeprefix("export ").strip()
		os.environ.setdefault(k, v.strip().strip('"').strip("'"))
