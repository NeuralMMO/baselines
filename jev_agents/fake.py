"""An offline stand-in for the System One service, for dry runs and tests.

``FakeTransport`` plugs into ``SystemOneClient(transport=...)``, so the whole System One
path (request bodies, parsing, usage, reflection, batching) runs without a network or a
key. Answers are deterministic per (seed, question) and mean nothing.
"""

import hashlib
import json
import random


class FakeTransport:
	def __init__(self, seed: int = 0, status: int = 200):
		self.seed = seed
		self.status = status
		self.calls = 0

	def __call__(self, url: str, headers: dict, payload: bytes, timeout: float):
		self.calls += 1
		if self.status != 200:
			return self.status, b'{"detail": "fake failure"}', {}
		body = json.loads(payload)
		answers = {name: self._answer(name, q) for name, q in body["questions"].items()}
		usage = {"input_tokens": max(1, len(payload) // 4), "output_tokens": 0}
		reply = {"model": body.get("model", "fake"), "answers": answers, "usage": usage}
		return 200, json.dumps(reply).encode(), {}

	def _rng(self, name: str, question: dict) -> random.Random:
		key = json.dumps({"seed": self.seed, "name": name, "q": question}, sort_keys=True)
		return random.Random(hashlib.sha256(key.encode()).hexdigest())

	def _answer(self, name: str, question: dict) -> dict:
		rng = self._rng(name, question)
		criteria = question.get("criteria") or []
		if question.get("type") == "choice":
			ids = sorted(criteria)
			weights = [rng.random() ** 3 for _ in ids]
			total = sum(weights) or 1.0
			probs = {i: round(w / total, 4) for i, w in zip(ids, weights, strict=True)}
			choice = max(probs, key=probs.get)
			return {
				"type": "choice",
				"choice": choice,
				"probabilities": probs,
				"confidence": probs[choice],
			}
		levels = len(criteria) if isinstance(criteria, list) else 4
		return {"type": "score", "score": round(rng.uniform(0, max(levels - 1, 1)), 2)}
