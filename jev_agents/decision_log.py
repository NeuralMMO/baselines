"""JSONL session log: one object per line, with Jevler2's DecisionLog field names.

Kinds: ``session`` (config and roster), ``decision``, ``event``, ``fit`` (end-of-episode
fit score) and ``episode_end`` (the summary). The API key is never written.
"""

import json
import threading
from datetime import datetime
from pathlib import Path


class DecisionLog:
	def __init__(self, directory, stamp: str | None = None):
		self.dir = Path(directory)
		self.dir.mkdir(parents=True, exist_ok=True)
		stamp = stamp or datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
		path = self.dir / f"session_{stamp}.jsonl"
		n = 2
		while path.exists():
			path = self.dir / f"session_{stamp}_{n}.jsonl"
			n += 1
		self.path = path
		self._file = path.open("w", encoding="utf-8")
		self._lock = threading.Lock()
		self.context: dict = {"run_id": stamp}
		self.listeners: list = []  # callables(entry), e.g. the debug view

	def set_context(self, **values) -> None:
		self.context.update(values)

	def record(self, kind: str, data: dict) -> None:
		entry = dict(self.context)
		entry.update(data)
		entry["kind"] = kind
		entry["wall"] = datetime.now().isoformat(timespec="seconds")
		with self._lock:
			self._file.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
			self._file.flush()
		for fn in self.listeners:
			fn(entry)

	def close(self) -> None:
		self._file.close()


class MemoryLog(DecisionLog):
	"""Keeps entries in memory instead of a file (tests)."""

	def __init__(self):
		self.context = {"run_id": "memory"}
		self.listeners = []
		self.entries: list[dict] = []
		self._lock = threading.Lock()

	def record(self, kind: str, data: dict) -> None:
		entry = dict(self.context, **data, kind=kind)
		with self._lock:
			self.entries.append(entry)

	def close(self) -> None:
		pass
