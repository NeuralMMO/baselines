import json
import random

import pytest

from jev_agents.fake import FakeTransport
from jev_agents.providers import BuiltinProvider, SystemOneProvider, make_provider

OPTIONS = [
	{
		"id": "forage_food",
		"type": "forage",
		"target": "food",
		"desc": "eat at the bushes",
		"dist": 3,
		"args": {},
	},
	{
		"id": "explore_n",
		"type": "explore",
		"target": "n",
		"desc": "explore north",
		"dist": 0,
		"args": {},
	},
	{"id": "rest", "type": "rest", "target": "", "desc": "rest in place", "dist": 0, "args": {}},
]


def ctx(**kw):
	values = {
		"menu": "action",
		"char_id": "ada",
		"char_name": "Ada",
		"state_shared": "shared rules",
		"state_section": "You are Ada.",
		"state_text": "shared rules\n\nYou are Ada.",
		"instructions": "What does Ada do next?",
		"options": OPTIONS,
		"danger_instructions": "How dangerous?",
		"danger_levels": ["safe", "mild", "serious", "critical"],
		"fit_instructions": "How well did it fit?",
		"fit_levels": ["against", "neutral", "fits", "strongly"],
		"state": {
			"hp": 100,
			"food": 30,
			"water": 90,
			"gold": 0,
			"personality": "cautious",
			"threat_dist": 99,
			"help_need": "",
			"help_dist": 99,
		},
	}
	values.update(kw)
	return values


class Recorder(FakeTransport):
	def __call__(self, url, headers, payload, timeout):
		self.last = json.loads(payload)
		self.url = url
		return super().__call__(url, headers, payload, timeout)


def test_the_request_has_the_jevler_questions():
	transport = Recorder()
	p = SystemOneProvider({"adapter": "systemone", "retries": 0}, transport=transport)
	res, _ms = p.decide(ctx(), 5.0)
	body = transport.last
	assert transport.url.endswith("/v1/systemone")
	assert body["model"] == "jev-latest"
	assert body["state"] == "shared rules\n\nYou are Ada."
	assert body["questions"]["action"]["criteria"] == {o["id"]: o["desc"] for o in OPTIONS}
	assert body["questions"]["danger"]["type"] == "score"
	assert body["questions"]["fit"]["criteria"] == ctx()["fit_levels"]
	assert res["action"] in {o["id"] for o in OPTIONS}
	assert res["usage"]["input_tokens"] > 0
	assert 0 <= res["danger"] <= 3


def test_an_http_error_becomes_an_error_result():
	p = SystemOneProvider(
		{"adapter": "systemone", "retries": 0}, transport=FakeTransport(status=500)
	)
	res, _ms = p.decide(ctx(), 5.0)
	assert res["error"].startswith("HTTP 500")


def test_a_missing_key_is_an_error_not_a_crash(monkeypatch):
	monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
	res, _ms = SystemOneProvider({"adapter": "systemone"}).decide(ctx(), 5.0)
	assert "TYPESAFE_API_KEY" in res["error"]


def test_a_batch_answers_each_survivor():
	transport = Recorder()
	p = SystemOneProvider({"adapter": "systemone", "retries": 0}, transport=transport)
	bram = ctx(char_id="bram", char_name="Bram", state_section="You are Bram.")
	out, _ms = p.decide_batch([ctx(), bram], 5.0)
	assert transport.last["state"].count("shared rules") == 1
	assert {"action_ada", "action_bram", "danger_bram"} <= set(transport.last["questions"])
	assert out["ada"]["action"] and out["bram"]["action"]
	assert out["_usage"]["input_tokens"] > 0


@pytest.mark.parametrize(
	"personality", ["cautious", "greedy", "altruist", "loner", "aggressive", "farmer", ""]
)
def test_the_offline_bot_always_returns_an_offered_id(personality):
	bot = BuiltinProvider(seed=3)
	rng = random.Random(personality)
	for _ in range(30):
		state = dict(
			ctx()["state"],
			personality=personality,
			food=rng.randint(0, 100),
			hp=rng.randint(1, 100),
		)
		res = bot.decide_local(ctx(state=state))
		assert res["action"] in {o["id"] for o in OPTIONS}
		assert res["fit"] in (1.0, 3.0)


def test_unknown_adapters_are_refused():
	with pytest.raises(ValueError, match="unknown provider"):
		make_provider({"adapter": "nope"})
