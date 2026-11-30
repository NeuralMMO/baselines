"""Model-facing text lives in ``jev_agents/prompts/`` and is re-read for every decision,
as in Jevler2, so a prompt edit takes effect without a restart."""

import json
import re
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
_VAR = re.compile(r"\{\{(\w+)\}\}")
_dir = PACKAGE / "prompts"


def set_dir(path) -> None:
	"""Use another prompt folder (a prompt pack); relative paths are from the repo root."""
	global _dir
	p = Path(path)
	_dir = p if p.is_absolute() else PACKAGE.parent / p


def text(name: str) -> str:
	return (_dir / name).read_text(encoding="utf-8").strip("\r\n")


def fill(template: str, values: dict) -> str:
	return _VAR.sub(lambda m: str(values.get(m.group(1), "")), template)


def render(name: str, values: dict) -> str:
	return fill(text(name), values).strip()


def lines(name: str) -> list[str]:
	return [ln.strip() for ln in text(name).splitlines() if ln.strip()]


def actions() -> dict:
	return json.loads(text("actions.json"))


def action_desc(kind: str, values: dict) -> str:
	return fill(actions()[kind], values)


def placeholders(name: str) -> set[str]:
	return set(_VAR.findall(text(name)))
