import json

from llm_harness_fixtures import full_snapshot

from llm_harness.frame import FRAME_KEYS, build_frame
from llm_harness.perception import Entity, to_state
from llm_harness.policy import Decision
from llm_harness.systemone import Response

ANSWERS = {
	"action": {"type": "choice", "choice": "attack", "confidence": 0.91},
	"attack_target": {"type": "choice", "choice": "3", "confidence": 0.8},
}


def model_decision(**overrides) -> Decision:
	values = {
		"action": {"Attack": {"Style": 0, "Target": 3}},
		"source": "model",
		"option_id": "attack:3:melee",
		"confidence": 0.91,
		"response": Response(
			model="jev-1.14.0",
			answers=ANSWERS,
			input_tokens=389,
			output_tokens=58,
			latency_ms=142.35,
		),
	}
	values.update(overrides)
	return Decision(**values)


def test_frame_is_json_ready_and_has_no_extra_fields():
	frame = build_frame(full_snapshot(), model_decision())

	assert json.loads(json.dumps(frame)) == frame
	assert set(frame) == FRAME_KEYS
	assert "Bearer" not in json.dumps(frame)


def test_frame_carries_the_exact_request_and_response():
	snapshot = full_snapshot()
	decision = model_decision()
	frame = build_frame(snapshot, decision)

	assert frame["state"]["you"]["health"] == 100
	assert frame["questions"]["action"]["type"] == "choice"
	assert frame["answers"] == ANSWERS
	assert frame["request_sent"] is True
	assert frame["model"] == "jev-1.14.0"
	assert frame["latency_ms"] == 142.3
	assert frame["input_tokens"] == 389
	assert frame["output_tokens"] == 58
	assert frame["confidence"] == 0.91
	assert frame["option"] == "attack:3:melee"
	assert frame["source"] == "model"


def test_frame_rebuilds_display_data_when_a_rule_skipped_the_request():
	frame = build_frame(full_snapshot(), Decision(action={}, source="rules"))

	assert frame["request_sent"] is False
	assert frame["answers"] == {}
	assert frame["latency_ms"] is None
	assert frame["model"] is None
	assert frame["state"]["you"]["health"] == 100
	assert frame["questions"]["action"]["type"] == "choice"


def test_frame_reuses_the_decisions_request_verbatim():
	decision = model_decision(state={"display": "from decision"}, questions={"q": {}})
	frame = build_frame(full_snapshot(), decision)

	assert frame["state"] == {"display": "from decision"}
	assert frame["questions"] == {"q": {}}


def test_grid_matches_the_state_map_and_entity_markers_are_centred():
	snapshot = full_snapshot()
	frame = build_frame(snapshot, model_decision())

	assert frame["map"]["rows"] == frame["state"]["map"]["rows"]
	assert len(frame["map"]["rows"]) == 15
	assert frame["map"]["radius"] == 7
	markers = {entity["index"]: entity for entity in frame["entities"]}
	assert markers[3]["row"] == 7
	assert markers[3]["col"] == 8
	assert markers[3]["kind"] == "player"
	assert markers[5]["row"] == 5
	assert markers[5]["col"] == 7


def test_entities_outside_the_window_are_not_drawn():
	snapshot = full_snapshot(
		entities=(
			Entity(0, 0, "npc", 0, 20, 10, 10, 10, 1),
			Entity(1, 1, "you", 0, 0, 10, 10, 10, 1),
		)
	)

	frame = build_frame(snapshot, model_decision())

	assert [entity["index"] for entity in frame["entities"]] == [1]


def test_frame_carries_vitals_task_inventory_and_market():
	frame = build_frame(full_snapshot(), model_decision())

	assert frame["you"] == {"health": 100, "food": 80, "water": 90, "gold": 5}
	assert frame["task"] == {"text": "Eat 3 food.", "progress": 0.5, "complete": False}
	assert frame["inventory"][0] == {
		"slot": 0,
		"item": "ration",
		"level": 1,
		"quantity": 2,
		"equipped": False,
	}
	assert frame["market"][0] == {"buy_index": 4, "item": "spear", "level": 3, "price": 4}


def test_frame_inventory_and_market_match_the_state_serialization():
	snapshot = full_snapshot()
	frame = build_frame(snapshot, model_decision())

	assert frame["inventory"] == to_state(snapshot)["inventory"]
	assert frame["market"] == to_state(snapshot)["market"]


def test_error_and_idle_decisions_still_produce_a_frame():
	frame = build_frame(full_snapshot(), Decision(action={}, source="error", error="HTTP 503"))

	assert frame["error"] == "HTTP 503"
	assert frame["request_sent"] is False
	assert frame["action"] == {}
