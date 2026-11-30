import pytest
from jev_agents_fixtures import make_board, make_body, make_terrain, make_view

from jev_agents import rules as R
from jev_agents.providers import BuiltinProvider, OnlyOptionProvider, SystemOneProvider


@pytest.fixture
def board():
	b = make_board(
		make_terrain({(10, 14): R.FOLIAGE}), provider={"adapter": "systemone", "fake": True}
	)
	b.observe(1, {"ada": make_view(make_body(food=60)), "bram": make_view(make_body(2, 3, 3))})
	yield b
	b.close()


def decisions(board):
	return [e for e in board.log.entries if e["kind"] == "decision"]


def test_the_fake_service_drives_the_system_one_path(board):
	assert isinstance(board.brains[0].provider, SystemOneProvider)
	board.decide()
	logged = decisions(board)
	assert len(logged) == 2
	for e in logged:
		assert e["valid"], e["error"]
		assert e["adapter"] == "systemone"
		assert e["usage"]["input_tokens"] > 0
		assert e["chosen"] in e["options"]
		assert "true_danger" in e and "fit_of" in e and "batch" in e
	assert board.api_input_tokens > 0


def test_a_stale_answer_is_logged_not_applied(board):
	brain = board.brains[0]
	ctx = brain.make_context("action", "idle")
	brain.apply({"action": "attack_n999", "probs": {}, "danger": 0.0}, ctx, 12.0)
	entry = decisions(board)[-1]
	assert not entry["valid"]
	assert "no longer valid" in entry["error"]
	assert brain.s.stats["invalid"] == 1
	assert brain.s.is_idle()


def test_an_api_error_stays_visible(board):
	brain = board.brains[0]
	ctx = brain.make_context("action", "idle")
	brain.apply({"error": "HTTP 500: boom"}, ctx, 5.0)
	entry = decisions(board)[-1]
	assert not entry["valid"] and entry["error"] == "HTTP 500: boom"
	assert brain.cooldown > 0


def test_a_one_option_menu_is_applied_without_asking(board):
	brain = board.brains[0]
	ctx = brain.make_context("action", "idle")
	ctx["options"] = ctx["options"][:1]
	assert isinstance(brain.local_provider(ctx), OnlyOptionProvider)


def test_the_offline_bot_takes_over_once_the_budget_is_spent(board):
	board.api_input_tokens = 10**9
	board.decide()
	logged = decisions(board)
	assert logged and all(e["budget_fallback"] and e["adapter"] == "builtin" for e in logged)
	assert isinstance(board.brains[0]._fallback, BuiltinProvider)
	events = [e["text"] for e in board.log.entries if e["kind"] == "event"]
	assert any("budget" in t for t in events)


def test_falling_hungry_triggers_one_decision(board):
	brain = board.brains[0]
	brain.cooldown = 5  # not due on the interval
	brain.since = 0
	board.observe(2, {"ada": make_view(make_body(food=20)), "bram": make_view(make_body(2, 3, 3))})
	assert brain.due() == ("action", "hungry")
	assert brain.due() is None  # once per dip


def test_parallel_mode_sends_one_batch(board):
	board.cfg["decision_mode"] = "parallel"
	board.decide()
	logged = decisions(board)
	assert len(logged) == 2
	assert board.batches == 1 and board.api_requests == 1
	assert all(e["batch"]["size"] == 2 for e in logged)
