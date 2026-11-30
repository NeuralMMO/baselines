import random

from llm_harness_fixtures import full_snapshot, make_snapshot

from llm_harness.actions import option_id_for
from llm_harness.perception import Entity, Item, Option
from llm_harness.questions import (
	ACTION_QUESTION,
	ATTACK_STYLE_QUESTION,
	ATTACK_TARGET_QUESTION,
	BUY_QUESTION,
	DESTROY_QUESTION,
	GIVE_GOLD_AMOUNT_QUESTION,
	GIVE_GOLD_TARGET_QUESTION,
	GIVE_ITEM_QUESTION,
	GIVE_TARGET_QUESTION,
	MOVE_QUESTION,
	SELL_ITEM_QUESTION,
	SELL_PRICE_QUESTION,
	USE_QUESTION,
	build_questions,
	compose_action,
)


def test_action_question_lists_only_legal_heads_plus_stay():
	questions = build_questions(full_snapshot())

	assert set(questions[ACTION_QUESTION]["criteria"]) == {
		"move",
		"attack",
		"use",
		"destroy",
		"sell",
		"buy",
		"give",
		"give_gold",
		"stay",
	}


def test_head_criteria_shrink_with_the_menu():
	questions = build_questions(make_snapshot())

	assert set(questions[ACTION_QUESTION]["criteria"]) == {"move", "attack", "stay"}


def test_every_question_is_a_choice_with_at_least_two_criteria():
	for name, question in build_questions(full_snapshot()).items():
		assert question["type"] == "choice", name
		assert len(question["criteria"]) >= 2, name
		assert question["instructions"], name


def test_questions_match_the_legal_menu():
	questions = build_questions(full_snapshot())

	assert list(questions[MOVE_QUESTION]["criteria"]) == ["north", "east", "stay"]
	assert set(questions[ATTACK_TARGET_QUESTION]["criteria"]) == {"3", "5"}
	assert set(questions[ATTACK_STYLE_QUESTION]["criteria"]) == {"melee", "range"}
	assert set(questions[SELL_PRICE_QUESTION]["criteria"]) == {"10", "50"}
	assert set(questions[BUY_QUESTION]["criteria"]) == {"4", "6"}
	assert set(questions[GIVE_TARGET_QUESTION]["criteria"]) == {"3", "5"}
	assert set(questions[GIVE_GOLD_TARGET_QUESTION]["criteria"]) == {"3", "5"}


def test_single_option_heads_are_left_to_compose():
	questions = build_questions(full_snapshot())

	assert USE_QUESTION not in questions
	assert DESTROY_QUESTION not in questions
	assert SELL_ITEM_QUESTION not in questions
	assert GIVE_ITEM_QUESTION not in questions
	assert GIVE_GOLD_AMOUNT_QUESTION not in questions


def test_criteria_describe_the_entities_and_listings():
	questions = build_questions(full_snapshot())

	assert "player at distance 1" in questions[ATTACK_TARGET_QUESTION]["criteria"]["3"]
	assert "spear level 3 for 4 gold" in questions[BUY_QUESTION]["criteria"]["4"]


def test_item_criteria_describe_the_item():
	options = (
		Option("move:stay", "Move", {"Direction": 4}),
		Option("use:0", "Use", {"InventoryItem": 0}),
		Option("use:1", "Use", {"InventoryItem": 1}),
	)
	snapshot = make_snapshot(
		options=options,
		inventory=(Item(0, 16, 1, 2, False), Item(1, 17, 2, 1, True)),
	)

	criteria = build_questions(snapshot)[USE_QUESTION]["criteria"]

	assert criteria["0"] == "ration level 1, quantity 2"
	assert criteria["1"] == "potion level 2, quantity 1, equipped"


def test_single_option_questions_are_not_asked():
	options = (
		Option("move:stay", "Move", {"Direction": 4}),
		Option("attack:3:melee", "Attack", {"Style": 0, "Target": 3}),
	)
	snapshot = make_snapshot(options=options, entities=(Entity(3, 7, "npc", 1, 0, 90, 50, 50, 2),))

	questions = build_questions(snapshot)

	assert ACTION_QUESTION in questions
	assert MOVE_QUESTION not in questions
	assert ATTACK_TARGET_QUESTION not in questions
	assert ATTACK_STYLE_QUESTION not in questions


def test_empty_menu_asks_nothing():
	assert build_questions(make_snapshot(options=())) == {}


def test_compose_move():
	action = compose_action(
		{"action": {"choice": "move"}, "move_direction": {"choice": "north"}},
		make_snapshot(),
	)

	assert action == {"Move": {"Direction": 0}}


def test_compose_stay():
	assert compose_action({"action": {"choice": "stay"}}, make_snapshot()) == {
		"Move": {"Direction": 4}
	}


def test_compose_attack():
	action = compose_action(
		{
			"action": {"choice": "attack"},
			"attack_target": {"choice": "5"},
			"attack_style": {"choice": "range"},
		},
		full_snapshot(),
	)

	assert action == {"Attack": {"Style": 1, "Target": 5}}


def test_compose_sell():
	action = compose_action(
		{
			"action": {"choice": "sell"},
			"sell_item": {"choice": "0"},
			"sell_price": {"choice": "50"},
		},
		full_snapshot(),
	)

	assert action == {"Sell": {"InventoryItem": 0, "Price": 49}}


def test_compose_buy():
	action = compose_action(
		{"action": {"choice": "buy"}, "buy_item": {"choice": "6"}},
		full_snapshot(),
	)

	assert action == {"Buy": {"MarketItem": 6}}


def test_compose_give():
	action = compose_action(
		{
			"action": {"choice": "give"},
			"give_item": {"choice": "0"},
			"give_target": {"choice": "5"},
		},
		full_snapshot(),
	)

	assert action == {"Give": {"InventoryItem": 0, "Target": 5}}


def test_compose_give_gold():
	action = compose_action(
		{
			"action": {"choice": "give_gold"},
			"give_gold_target": {"choice": "5"},
			"give_gold_amount": {"choice": "1"},
		},
		full_snapshot(),
	)

	assert action == {"GiveGold": {"Price": 0, "Target": 5}}


def test_compose_use_without_a_question():
	action = compose_action(
		{"action": {"choice": "use"}, "use_item": {"choice": "0"}},
		full_snapshot(),
	)

	assert action == {"Use": {"InventoryItem": 0}}


def test_compose_fills_in_the_single_legal_direction():
	snapshot = make_snapshot(options=(Option("move:east", "Move", {"Direction": 2}),))

	action = compose_action({"action": {"choice": "move"}}, snapshot)

	assert action == {"Move": {"Direction": 2}}


def test_compose_falls_back_when_the_action_answer_is_missing():
	assert compose_action({}, make_snapshot()) == {"Move": {"Direction": 4}}


def test_compose_falls_back_on_a_refusal():
	answers = {"action": {"type": "refusal"}}
	assert compose_action(answers, make_snapshot()) == {"Move": {"Direction": 4}}


def test_compose_falls_back_on_an_unknown_head():
	answers = {"action": {"choice": "dance"}}
	assert compose_action(answers, make_snapshot()) == {"Move": {"Direction": 4}}


def test_compose_falls_back_on_an_unknown_argument():
	answers = {"action": {"choice": "move"}, "move_direction": {"choice": "up"}}
	assert compose_action(answers, make_snapshot()) == {"Move": {"Direction": 4}}


def test_compose_ignores_answers_that_are_not_mappings():
	assert compose_action({"action": "move"}, make_snapshot()) == {"Move": {"Direction": 4}}


def test_compose_never_returns_an_illegal_action():
	rng = random.Random(0)
	snapshot = full_snapshot()
	questions = build_questions(snapshot)

	for _ in range(300):
		answers = {
			name: {"choice": rng.choice(list(question["criteria"]))}
			for name, question in questions.items()
		}
		action = compose_action(answers, snapshot)
		assert option_id_for(action, snapshot.options) is not None, answers
