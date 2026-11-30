import pytest
from llm_harness_fixtures import make_snapshot

from llm_harness.perception import Entity, Item, Option
from llm_harness.policy import SystemOnePolicy, survival_action
from llm_harness.systemone import Response

MOVE_MENU = (
	Option("move:north", "Move", {"Direction": 0}),
	Option("move:south", "Move", {"Direction": 1}),
	Option("move:east", "Move", {"Direction": 2}),
	Option("move:west", "Move", {"Direction": 3}),
	Option("move:stay", "Move", {"Direction": 4}),
)


class StubClient:
	def __init__(self, answers) -> None:
		self.answers = answers
		self.calls = 0

	def system_one(self, state, questions):
		self.calls += 1
		return Response(model="stub", answers=self.answers)


def hungry(**overrides):
	values = {
		"food": 10,
		"inventory": (Item(0, 16, 1, 2, False),),
		"options": (Option("use:0", "Use", {"InventoryItem": 0}), *MOVE_MENU),
	}
	values.update(overrides)
	return make_snapshot(**values)


def test_eats_a_ration_when_food_is_low():
	assert survival_action(hungry()) == {"Use": {"InventoryItem": 0}}


def test_eats_a_ration_when_water_is_low():
	assert survival_action(hungry(food=100, water=10)) == {"Use": {"InventoryItem": 0}}


def test_uses_a_potion_when_health_is_low():
	snapshot = hungry(
		health=20,
		food=100,
		water=100,
		inventory=(Item(1, 17, 1, 1, False),),
		options=(Option("use:1", "Use", {"InventoryItem": 1}), *MOVE_MENU),
	)

	assert survival_action(snapshot) == {"Use": {"InventoryItem": 1}}


def test_flees_when_hurt_and_a_threat_is_adjacent():
	snapshot = make_snapshot(
		health=20,
		options=MOVE_MENU,
		entities=(Entity(3, 7, "npc", 0, 1, 90, 50, 50, 2),),
	)

	assert survival_action(snapshot) == {"Move": {"Direction": 3}}


def test_does_not_flee_into_the_threat():
	snapshot = make_snapshot(
		health=20,
		options=(
			Option("move:east", "Move", {"Direction": 2}),
			Option("move:stay", "Move", {"Direction": 4}),
		),
		entities=(Entity(3, 7, "npc", 0, 1, 90, 50, 50, 2),),
	)

	assert survival_action(snapshot) is None


def test_does_nothing_when_comfortable():
	assert survival_action(make_snapshot()) is None


def test_rules_skip_the_model():
	client = StubClient({"action": {"choice": "stay"}})
	policy = SystemOnePolicy(client)

	decision = policy.act(hungry())

	assert decision.source == "rules"
	assert decision.action == {"Use": {"InventoryItem": 0}}
	assert decision.option_id == "use:0"
	assert client.calls == 0


def test_model_is_asked_when_the_rules_are_quiet():
	client = StubClient({"action": {"choice": "stay"}})
	policy = SystemOnePolicy(client)

	decision = policy.act(make_snapshot())

	assert decision.source == "model"
	assert decision.action == {"Move": {"Direction": 4}}
	assert decision.option_id == "move:stay"
	assert decision.confidence is None
	assert decision.response is not None
	assert client.calls == 1


def test_rules_can_be_disabled():
	client = StubClient({"action": {"choice": "stay"}})
	policy = SystemOnePolicy(client, use_rules=False)

	decision = policy.act(hungry())

	assert decision.source == "model"
	assert client.calls == 1


def test_no_questions_means_idle():
	client = StubClient({"action": {"choice": "stay"}})
	policy = SystemOnePolicy(client, use_rules=False)

	decision = policy.act(make_snapshot(options=()))

	assert decision.source == "idle"
	assert decision.action == {}
	assert client.calls == 0


def test_a_model_client_is_required_when_questions_exist():
	with pytest.raises(RuntimeError, match="needs a client"):
		SystemOnePolicy(use_rules=False).act(make_snapshot())
