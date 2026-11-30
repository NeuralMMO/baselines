"""The FakeClient answers must not depend on thread scheduling or call grouping."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "play_systemone.py"

spec = importlib.util.spec_from_file_location("play_systemone", SCRIPT)
play_systemone = importlib.util.module_from_spec(spec)
spec.loader.exec_module(play_systemone)

QUESTIONS = {
	"action": {
		"type": "choice",
		"criteria": {"stay": "Wait", "move": "Step", "attack": "Hit"},
	}
}
STATE = {"you": {"health": 100}}


def answers(client, names):
	return {
		name: client.system_one(STATE, {name: QUESTIONS["action"]}).answers[name]["choice"]
		for name in names
	}


def test_same_seed_answers_are_repeatable_under_any_call_order():
	one = answers(play_systemone.FakeClient(7), ["q1", "q2", "q3"])
	# Same questions, but asked one call at a time in a different order.
	two = answers(play_systemone.FakeClient(7), ["q3", "q1", "q2"])

	assert one["q1"] == two["q1"]
	assert one["q2"] == two["q2"]
	assert one["q3"] == two["q3"]


def test_different_seeds_do_not_all_collide():
	choices = {
		seed: play_systemone.FakeClient(seed)
		.system_one(STATE, QUESTIONS)
		.answers["action"]["choice"]
		for seed in range(12)
	}

	assert len(set(choices.values())) > 1
