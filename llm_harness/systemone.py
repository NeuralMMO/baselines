"""Minimal System One client for TypeSafe decision models such as Jev.

Standard library only, on purpose. The official ``typesafe-sdk`` requires
Python 3.11 and this project runs on 3.10, and the API is three fields: a
model, a ``state`` and a map of typed questions. Retries and timeouts are the
only things worth owning here, and owning them keeps the fast tests free of
network and of the SDK's dependency tree.

The key is read from ``TYPESAFE_API_KEY`` and never leaves this module except
in the ``Authorization`` header. It is never logged, echoed or included in an
exception message.
"""

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

DEFAULT_BASE_URL = "https://api.typesafe.ai"
DEFAULT_MODEL = "jev-latest"
DEFAULT_TIMEOUT = 20.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BACKOFF = 0.5

#: Statuses worth another attempt: rate limits and transient server faults.
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


class SystemOneError(RuntimeError):
	"""A request the client will not retry, or a retry budget that ran out."""

	def __init__(
		self,
		message: str,
		*,
		status: int | None = None,
		detail: Any = None,
		retry_after: float | None = None,
	) -> None:
		super().__init__(message)
		self.status = status
		self.detail = detail
		self.retry_after = retry_after


@dataclass(frozen=True)
class Response:
	"""One parsed System One response."""

	model: str
	answers: dict[str, dict] = field(default_factory=dict)
	input_tokens: int = 0
	output_tokens: int = 0
	latency_ms: float = 0.0

	def choice(self, name: str) -> str | None:
		"""The selected criterion of a choice question."""
		answer = self.answers.get(name) or {}
		value = answer.get("choice")
		return str(value) if isinstance(value, str) else None

	def confidence(self, name: str) -> float | None:
		"""How peaked the distribution was, for choice and score questions."""
		return _number(self.answers.get(name) or {}, "confidence")

	def noul(self, name: str) -> float | None:
		"""The probability that a yes/no question is true."""
		return _number(self.answers.get(name) or {}, "noul")

	def score(self, name: str) -> float | None:
		"""The probability-weighted position along a score question's levels."""
		return _number(self.answers.get(name) or {}, "score")

	def probabilities(self, name: str) -> dict:
		"""The full distribution behind an answer, keyed as the service sent it."""
		answer = self.answers.get(name) or {}
		value = answer.get("probabilities")
		return dict(value) if isinstance(value, dict) else {}


class SystemOneClient:
	"""Calls ``POST /v1/systemone`` and returns typed answers.

	``transport`` is the seam for tests: a callable
	``(url, headers, payload, timeout) -> (status, body, headers)``. The default
	uses ``urllib``, so nothing here needs a third-party package.
	"""

	def __init__(
		self,
		api_key: str | None = None,
		*,
		base_url: str = DEFAULT_BASE_URL,
		model: str = DEFAULT_MODEL,
		timeout: float = DEFAULT_TIMEOUT,
		max_retries: int = DEFAULT_MAX_RETRIES,
		backoff: float = DEFAULT_BACKOFF,
		transport: Any = None,
	) -> None:
		key = api_key if api_key is not None else os.environ.get("TYPESAFE_API_KEY", "")
		if not key and transport is None:
			raise SystemOneError(
				"TYPESAFE_API_KEY is not set; export it or pass api_key= to SystemOneClient"
			)
		self.model = model
		self.base_url = base_url.rstrip("/")
		self.timeout = timeout
		self.max_retries = max(0, int(max_retries))
		self.backoff = backoff
		self._api_key = key
		self._transport = transport or _post

	def system_one(self, state: Any, questions: dict[str, dict]) -> Response:
		"""Evaluate every question against one shared ``state``."""
		if not questions:
			raise SystemOneError("questions must contain at least one question")
		payload = json.dumps({"model": self.model, "state": state, "questions": questions}).encode()
		url = f"{self.base_url}/v1/systemone"
		headers = {
			"Authorization": f"Bearer {self._api_key}",
			"Content-Type": "application/json",
			"Accept": "application/json",
		}

		last_error: SystemOneError | None = None
		for attempt in range(self.max_retries + 1):
			started = time.perf_counter()
			try:
				status, body, response_headers = self._transport(
					url, headers, payload, self.timeout
				)
			except urllib.error.URLError as exc:
				last_error = SystemOneError(f"could not reach {url}: {exc.reason}")
			else:
				latency_ms = (time.perf_counter() - started) * 1000
				if status == 200:
					return _parse(body, latency_ms)
				last_error = _error_from(status, body, _retry_after(response_headers))
				if status not in RETRY_STATUSES:
					raise last_error

			if attempt < self.max_retries:
				time.sleep(self._delay(attempt, last_error))

		assert last_error is not None
		raise last_error

	def _delay(self, attempt: int, error: SystemOneError) -> float:
		if error.retry_after is not None:
			return error.retry_after
		if self.backoff <= 0:
			return 0.0
		return self.backoff * (2**attempt) + random.uniform(0, 0.1)


def _post(url: str, headers: dict, payload: bytes, timeout: float) -> tuple[int, bytes, dict]:
	request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
	try:
		with urllib.request.urlopen(request, timeout=timeout) as response:
			return response.status, response.read(), dict(response.headers)
	except urllib.error.HTTPError as exc:
		with exc:
			return exc.code, exc.read(), dict(exc.headers or {})


def _parse(body: bytes, latency_ms: float) -> Response:
	try:
		data = json.loads(body)
	except (json.JSONDecodeError, TypeError) as exc:
		raise SystemOneError(f"response was not JSON: {body[:200]!r}") from exc
	if not isinstance(data, dict):
		raise SystemOneError(f"response was not a JSON object: {body[:200]!r}")

	answers = data.get("answers")
	if not isinstance(answers, dict):
		raise SystemOneError(f"response had no answers object: {body[:200]!r}")

	usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
	return Response(
		model=str(data.get("model", "")),
		answers=answers,
		input_tokens=int(usage.get("input_tokens", 0) or 0),
		output_tokens=int(usage.get("output_tokens", 0) or 0),
		latency_ms=latency_ms,
	)


def _error_from(status: int, body: bytes, retry_after: float | None = None) -> SystemOneError:
	"""Turn an error body into a message, keeping ``detail`` for the caller."""
	detail: Any = None
	message = f"HTTP {status}"
	try:
		parsed = json.loads(body)
	except (json.JSONDecodeError, TypeError):
		parsed = None

	if isinstance(parsed, dict):
		detail = parsed.get("detail", parsed)
		if isinstance(detail, list) and detail:
			first = detail[0]
			if isinstance(first, dict):
				location = ".".join(str(part) for part in first.get("loc", ()))
				message = f"HTTP {status}: {location}: {first.get('msg', 'invalid request')}"
			else:
				message = f"HTTP {status}: {detail[0]}"
		elif isinstance(detail, str):
			message = f"HTTP {status}: {detail}"
	else:
		text = body.decode("utf-8", "replace").strip()
		if text:
			detail = text[:500]
			message = f"HTTP {status}: {text[:200]}"

	return SystemOneError(message, status=status, detail=detail, retry_after=retry_after)


def _retry_after(headers: dict | None) -> float | None:
	"""``Retry-After`` in seconds, when the service sends one."""
	if not headers:
		return None
	for key, value in headers.items():
		if str(key).lower() == "retry-after":
			try:
				return max(0.0, float(value))
			except (TypeError, ValueError):
				return None
	return None


def _number(answer: dict, key: str) -> float | None:
	value = answer.get(key)
	if isinstance(value, bool):
		return None
	if isinstance(value, (int, float)):
		return float(value)
	return None
