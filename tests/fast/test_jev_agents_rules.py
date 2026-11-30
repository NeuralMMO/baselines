import json

from jev_agents_fixtures import make_board, make_body, make_terrain, make_view, ration

from jev_agents import prompts
from jev_agents import rules as R
from llm_harness import perception


def test_ids_match_the_harness_tables():
	assert R.ITEM_NAMES == perception.ITEM_NAMES
	assert perception.DIRECTIONS == R.DIRECTIONS
	assert perception.GLYPHS[R.FOLIAGE] == "f" and perception.GLYPHS[R.WATER] == "~"


def test_every_resource_has_its_material():
	for res in R.RESOURCES.values():
		assert R.RESOURCE_BY_MATERIAL[res.material] is res
		if res.tool:
			assert R.TOOL_FOR[res.tool] == res.kind


def test_every_option_type_has_a_description_template():
	templates = prompts.actions()
	board = make_board(make_terrain({(10, 14): R.FOLIAGE, (12, 10): R.HERB}))
	try:
		ada_view = make_view(make_body(food=40, gold=9), inventory=[ration()])
		board.observe(1, {"ada": ada_view, "bram": make_view(make_body(2, 10, 16))})
		ada = board.by_id("ada")
		types = {o["type"] for menu in ("action", "trade") for o in ada.valid_options(menu)}
		assert types <= set(templates)
		assert {
			"forage",
			"harvest",
			"eat",
			"give",
			"give_gold",
			"go_to",
			"trade_menu",
			"sell",
		} <= types
	finally:
		board.close()


def test_prompt_placeholders_are_all_filled():
	board = make_board()
	try:
		board.observe(1, {"ada": make_view(make_body()), "bram": make_view(make_body(2, 10, 16))})
		values = set(board._values(board.by_id("ada")))
		help_values = {"requester", "need", "requester_info", "help_cost"}
		for name in (
			"state_shared.txt",
			"state_character.txt",
			"action_question.txt",
			"trade_question.txt",
			"danger_question.txt",
			"fit_question.txt",
			"help_question.txt",
		):
			missing = prompts.placeholders(name) - values - help_values
			assert not missing, f"{name}: {missing}"
	finally:
		board.close()


def test_actions_json_is_valid_json():
	json.loads(prompts.text("actions.json"))
