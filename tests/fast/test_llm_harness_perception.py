import json

import pytest
from llm_harness_fixtures import full_menu, full_snapshot, make_snapshot

from llm_harness.perception import (
	MAP_WIDTH,
	Entity,
	Listing,
	Option,
	legal_view,
	render_entities,
	render_map,
	render_market,
	render_prompt,
	to_state,
)


def test_render_map_marks_self_and_unknown_materials():
	tiles = [2] * (MAP_WIDTH * MAP_WIDTH)
	tiles[0] = 99
	lines = render_map(tuple(tiles)).splitlines()

	assert len(lines) == MAP_WIDTH
	assert all(len(line) == MAP_WIDTH for line in lines)
	assert lines[0][0] == "?"
	assert lines[0][1] == "."
	assert lines[MAP_WIDTH // 2][MAP_WIDTH // 2] == "@"


def test_render_map_rejects_wrong_length():
	with pytest.raises(ValueError, match="225 material ids"):
		render_map((2, 2, 2))


def test_render_entities_keeps_action_index_and_signed_offset():
	entity = Entity(
		index=7, entity_id=42, kind="npc", dr=-1, dc=3, health=5, food=6, water=7, item_level=8
	)

	line = render_entities((entity,))

	assert line.startswith("[7] npc d=(-1,+3)")
	assert "hp=5 food=6 water=7 lvl=8" in line


def test_render_entities_handles_empty_view():
	assert render_entities(()) == "none in view"


def test_render_market_filters_by_gold_and_sorts_by_price():
	market = (
		Listing(0, 5, 2, 50),
		Listing(1, 6, 1, 3),
		Listing(2, 7, 1, 10),
	)

	lines = render_market(market, gold=10).splitlines()

	assert lines == ["[1] bow lvl=1 price=3g", "[2] wand lvl=1 price=10g"]


def test_render_market_handles_nothing_affordable():
	assert render_market((Listing(0, 5, 1, 99),), gold=1) == "nothing you can afford"


def test_render_prompt_contains_goal_vitals_and_option_ids():
	prompt = render_prompt(make_snapshot())

	assert "tick 10/1024, agent 1" in prompt
	assert "Goal: Eat 3 food. [progress 50%]" in prompt
	assert "health=100 food=80 water=90 gold=5" in prompt
	assert "move:north" in prompt
	assert "attack:3:melee" in prompt


def test_render_prompt_marks_completed_task():
	prompt = render_prompt(make_snapshot(task_completed=True))
	assert "Goal: Eat 3 food. [complete]" in prompt


def test_render_prompt_handles_empty_optional_sections():
	prompt = render_prompt(make_snapshot(entities=(), inventory=(), market=(), history=()))

	assert "none in view" in prompt
	assert "empty" in prompt
	assert "nothing you can afford" in prompt
	assert "Last actions:\nnone" in prompt


def test_snapshot_distance_is_chebyshev():
	entity = Entity(0, 1, "player", 3, -5, 1, 1, 1, 1)
	assert entity.distance == 5


def test_legal_view_groups_every_head():
	view = legal_view(full_menu())

	assert view["move"] == ["north", "east", "stay"]
	assert view["attack_targets"] == [3, 5]
	assert view["attack_styles"] == ["melee", "range"]
	assert view["use"] == [0]
	assert view["destroy"] == [0]
	assert view["sell"] == [{"slot": 0, "gold": 10}, {"slot": 0, "gold": 50}]
	assert view["buy"] == [4, 6]
	assert view["give"] == [{"slot": 0, "target": 3}, {"slot": 0, "target": 5}]
	assert view["give_gold"] == [{"target": 3, "gold": 1}, {"target": 5, "gold": 1}]


def test_legal_view_omits_empty_heads():
	assert legal_view((Option("move:stay", "Move", {"Direction": 4}),)) == {"move": ["stay"]}


def test_legal_view_of_an_empty_menu_is_empty():
	assert legal_view(()) == {}


def test_to_state_is_json_serialisable_and_names_its_parts():
	state = to_state(full_snapshot())
	round_tripped = json.loads(json.dumps(state))

	assert round_tripped == state
	assert state["tick"] == 10
	assert state["ticks_left"] == 1014
	assert state["you"] == {"agent_id": 1, "health": 100, "food": 80, "water": 90, "gold": 5}
	assert state["task"] == {"text": "Eat 3 food.", "progress": 0.5, "complete": False}
	assert state["reward_last_tick"] == 0.25
	assert len(state["map"]["rows"]) == MAP_WIDTH
	assert state["entities"][0] == {
		"target": 3,
		"kind": "player",
		"distance": 1,
		"dr": 0,
		"dc": 1,
		"health": 90,
		"food": 50,
		"water": 50,
		"item_level": 2,
	}
	assert state["inventory"] == [
		{"slot": 0, "item": "ration", "level": 1, "quantity": 2, "equipped": False}
	]
	assert state["market"][0] == {"buy_index": 4, "item": "spear", "level": 3, "price": 4}
	assert state["legal"] == legal_view(full_snapshot().options)
	assert state["history"] == ["tick 9: move:north -> +0.00"]


def test_to_state_keeps_history_short():
	state = to_state(make_snapshot(history=tuple(f"tick {tick}" for tick in range(20))))

	assert len(state["history"]) == 8
	assert state["history"][-1] == "tick 19"


def test_to_state_respects_the_entity_limit():
	entities = tuple(
		Entity(index, index, "player", 0, index, 100, 100, 100, 1) for index in range(30)
	)
	state = to_state(make_snapshot(entities=entities), entity_limit=5)

	assert len(state["entities"]) == 5


def test_to_state_handles_a_finished_episode():
	state = to_state(make_snapshot(tick=2000, horizon=1024))
	assert state["ticks_left"] == 0
