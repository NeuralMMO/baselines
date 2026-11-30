import json
import urllib.error

import pytest

from llm_harness.systemone import Response, SystemOneClient, SystemOneError

STATE = {"you": {"health": 100, "food": 5}}
QUESTIONS = {
	"action": {
		"type": "choice",
		"instructions": "Pick one.",
		"criteria": {"move": "Step", "stay": "Wait"},
	}
}


class FakeTransport:
	"""Records the request and replays canned responses or exceptions."""

	def __init__(self, *results) -> None:
		self.results = list(results)
		self.calls: list[dict] = []

	def __call__(self, url, headers, payload, timeout):
		self.calls.append(
			{
				"url": url,
				"headers": dict(headers),
				"body": json.loads(payload),
				"timeout": timeout,
			}
		)
		result = self.results.pop(0)
		if isinstance(result, BaseException):
			raise result
		return result


def ok(answers=None, input_tokens=389, output_tokens=58):
	body = {
		"model": "jev-1.14.0",
		"answers": answers
		if answers is not None
		else {
			"action": {
				"type": "choice",
				"choice": "move",
				"confidence": 0.8,
				"probabilities": {"move": 0.8, "stay": 0.2},
			}
		},
		"usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
	}
	return (200, json.dumps(body).encode(), {})


def client(transport, **kwargs):
	return SystemOneClient("test-key", transport=transport, backoff=0.0, **kwargs)


def test_a_custom_transport_does_not_need_an_api_key(monkeypatch):
	monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
	transport = FakeTransport(ok())

	client = SystemOneClient(transport=transport, backoff=0.0)
	client.system_one(STATE, QUESTIONS)

	assert transport.calls[0]["headers"]["Authorization"] == "Bearer "


def test_the_default_transport_still_requires_an_api_key(monkeypatch):
	monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

	with pytest.raises(SystemOneError, match="TYPESAFE_API_KEY"):
		SystemOneClient()


def test_request_carries_the_model_state_questions_and_bearer_token():
	transport = FakeTransport(ok())

	client(transport).system_one(STATE, QUESTIONS)

	call = transport.calls[0]
	assert call["url"] == "https://api.typesafe.ai/v1/systemone"
	assert call["headers"]["Authorization"] == "Bearer test-key"
	assert call["headers"]["Content-Type"] == "application/json"
	assert call["body"] == {"model": "jev-latest", "state": STATE, "questions": QUESTIONS}


def test_custom_model_and_base_url():
	transport = FakeTransport(ok())

	client(transport, model="jev-1.13.0", base_url="https://example.test/").system_one(
		STATE, QUESTIONS
	)

	assert transport.calls[0]["url"] == "https://example.test/v1/systemone"
	assert transport.calls[0]["body"]["model"] == "jev-1.13.0"


def test_parses_answers_usage_and_latency():
	response = client(FakeTransport(ok())).system_one(STATE, QUESTIONS)

	assert response.model == "jev-1.14.0"
	assert response.choice("action") == "move"
	assert response.confidence("action") == 0.8
	assert response.probabilities("action") == {"move": 0.8, "stay": 0.2}
	assert response.input_tokens == 389
	assert response.output_tokens == 58
	assert response.latency_ms >= 0


def test_response_helpers_cover_every_question_type():
	response = Response(
		model="jev-1.14.0",
		answers={
			"urgent": {"type": "noul", "noul": 0.91},
			"tone": {"type": "choice", "choice": "calm", "confidence": 0.7},
			"severity": {"type": "score", "score": 1.5, "confidence": 0.6},
			"refused": {"type": "refusal"},
		},
	)

	assert response.noul("urgent") == 0.91
	assert response.choice("tone") == "calm"
	assert response.score("severity") == 1.5
	assert response.choice("refused") is None
	assert response.noul("missing") is None
	assert response.probabilities("urgent") == {}


def test_retries_a_503_then_succeeds():
	transport = FakeTransport((503, b'{"detail": "busy"}', {}), ok())

	response = client(transport).system_one(STATE, QUESTIONS)

	assert len(transport.calls) == 2
	assert response.model == "jev-1.14.0"


def test_retries_a_network_error_then_succeeds():
	transport = FakeTransport(urllib.error.URLError("connection reset"), ok())

	response = client(transport).system_one(STATE, QUESTIONS)

	assert len(transport.calls) == 2
	assert response.choice("action") == "move"


def test_gives_up_after_the_retry_budget():
	transport = FakeTransport((503, b"{}", {}), (503, b"{}", {}))

	with pytest.raises(SystemOneError) as caught:
		client(transport, max_retries=1).system_one(STATE, QUESTIONS)

	assert caught.value.status == 503
	assert len(transport.calls) == 2


def test_does_not_retry_a_422():
	body = json.dumps(
		{
			"detail": [
				{
					"loc": ["body", "questions", "action", "choice", "criteria"],
					"msg": "Dictionary should have at most 255 items after validation",
					"type": "too_long",
				}
			]
		}
	).encode()
	transport = FakeTransport((422, body, {}))

	with pytest.raises(SystemOneError) as caught:
		client(transport).system_one(STATE, QUESTIONS)

	assert caught.value.status == 422
	assert "body.questions.action.choice.criteria" in str(caught.value)
	assert len(transport.calls) == 1


def test_honours_retry_after():
	transport = FakeTransport((429, b"{}", {"Retry-After": "0"}), ok())

	response = client(transport).system_one(STATE, QUESTIONS)

	assert len(transport.calls) == 2
	assert response.model == "jev-1.14.0"


def test_missing_key_fails_before_any_call(monkeypatch):
	monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

	with pytest.raises(SystemOneError, match="TYPESAFE_API_KEY"):
		SystemOneClient()


def test_network_failure_message_does_not_leak_the_key():
	transport = FakeTransport(urllib.error.URLError("timeout"))

	with pytest.raises(SystemOneError) as caught:
		client(transport, max_retries=0).system_one(STATE, QUESTIONS)

	assert "test-key" not in str(caught.value)


def test_empty_questions_are_rejected_before_any_call():
	transport = FakeTransport()

	with pytest.raises(SystemOneError, match="at least one question"):
		client(transport).system_one(STATE, {})

	assert transport.calls == []


def test_non_json_response_raises():
	with pytest.raises(SystemOneError, match="not JSON"):
		client(FakeTransport((200, b"<html>oops</html>", {}))).system_one(STATE, QUESTIONS)


def test_response_without_answers_raises():
	body = json.dumps({"model": "jev-1.14.0"}).encode()

	with pytest.raises(SystemOneError, match="no answers"):
		client(FakeTransport((200, body, {}))).system_one(STATE, QUESTIONS)


def test_unknown_status_is_not_retried():
	transport = FakeTransport((401, b'{"detail": "invalid key"}', {}))

	with pytest.raises(SystemOneError) as caught:
		client(transport).system_one(STATE, QUESTIONS)

	assert caught.value.status == 401
	assert "invalid key" in str(caught.value)
	assert len(transport.calls) == 1
