import json
import threading
import urllib.request

import pytest

from jev_agents import config as config_mod
from jev_agents import live


def test_page_settings_are_bounded():
	cfg = live.game_config({"provider": "systemone", "ticks": 10**9, "budget": 999, "seed": 7})
	assert cfg["episode_ticks"] == 5000
	assert cfg["api_budget_usd"] == 5.0
	assert cfg["seed"] == 7
	fake = live.game_config({"provider": "fake"})
	assert fake["provider"]["adapter"] == "systemone" and fake["provider"]["fake"]
	with pytest.raises(ValueError):
		live.game_config({"provider": "something-else"})


def test_controls_pause_step_and_speed():
	state = live.LiveState()
	live.control(state, {"action": "pause"})
	assert state.paused
	live.control(state, {"action": "step"})
	assert state.steps == 1
	live._pace(state, 0.0)  # a single step passes while paused
	assert state.steps == 0
	live.control(state, {"speed": 999})
	assert state.speed == 60.0
	live.control(state, {"action": "stop"})
	assert state.stop


def test_the_feed_keeps_decisions_and_events_in_order():
	state = live.LiveState()
	listener = live._feed_listener(state, {"ada": "Ada"})
	listener(
		{
			"kind": "decision",
			"character": "ada",
			"tick": 3,
			"chosen": "forage_food",
			"chosen_desc": "eat at the bushes",
			"probs": {"forage_food": 0.7, "rest": 0.3},
			"true_danger": {"score": 0.4},
			"fit_of": {"chosen": "rest"},
		}
	)
	listener({"kind": "event", "character": "ada", "tick": 4, "text": "ate at the bushes"})
	listener({"kind": "session"})  # ignored
	snap = state.snapshot(0)
	assert [f["kind"] for f in snap["feed"]] == ["decision", "event"]
	assert snap["feed"][0]["who"] == "Ada" and snap["feed"][0]["top"][0] == ("forage_food", 0.7)
	assert state.snapshot(snap["seq"])["feed"] == []


def test_the_key_file_is_found_but_never_exposed(tmp_path, monkeypatch):
	monkeypatch.setattr(config_mod, "ROOT", tmp_path / "KevlerMMO")
	(tmp_path / "KevlerMMO").mkdir()
	assert live.find_key_file() is None
	(tmp_path / "Jevler2").mkdir()
	env = tmp_path / "Jevler2" / ".env"
	env.write_text("TYPESAFE_API_KEY=placeholder\n")  # pragma: allowlist secret
	assert live.find_key_file() == env
	info = live.setup_info(live.LiveState())
	assert info["has_key"] is True
	assert "placeholder" not in json.dumps(info)


def test_the_server_answers_and_a_second_viewer_reuses_the_first():
	state = live.LiveState()
	server, port = live._bind(18790, state, reuse=True)
	assert server is not None
	threading.Thread(target=server.serve_forever, daemon=True).start()
	try:
		with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/setup", timeout=5) as r:
			assert "fake" in json.loads(r.read())["providers"]
		again, again_port = live._bind(port, live.LiveState(), reuse=True)
		assert again is None and again_port == port
		other, other_port = live._bind(port, live.LiveState(), reuse=False)
		assert other is not None and other_port != port
		other.server_close()
	finally:
		server.shutdown()
		server.server_close()
