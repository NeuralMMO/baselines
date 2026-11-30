"""Shared Snapshot builders for the llm_harness tests.

Not a test module: pytest imports it as a plain helper beside the tests.
"""

from llm_harness.perception import MAP_WIDTH, Entity, Item, Listing, Option, Snapshot


def make_snapshot(**overrides) -> Snapshot:
	values = {
		"agent_id": 1,
		"tick": 10,
		"horizon": 1024,
		"health": 100,
		"food": 80,
		"water": 90,
		"gold": 5,
		"task_text": "Eat 3 food.",
		"task_progress": 0.5,
		"task_completed": False,
		"reward": 0.25,
		"tiles": tuple([2] * (MAP_WIDTH * MAP_WIDTH)),
		"entities": (
			Entity(3, 7, "player", 0, 1, 90, 50, 50, 2),
			Entity(5, 9, "npc", -2, 0, 40, 100, 100, 1),
		),
		"inventory": (Item(0, 16, 1, 2, False),),
		"market": (Listing(4, 5, 3, 4),),
		"options": (
			Option("move:north", "Move", {"Direction": 0}),
			Option("move:stay", "Move", {"Direction": 4}),
			Option("attack:3:melee", "Attack", {"Style": 0, "Target": 3}),
		),
		"history": ("tick 9: move:north -> +0.00",),
	}
	values.update(overrides)
	return Snapshot(**values)


def full_menu() -> tuple[Option, ...]:
	"""One legal option per head, with two choices wherever a head needs two."""
	return (
		Option("move:north", "Move", {"Direction": 0}),
		Option("move:east", "Move", {"Direction": 2}),
		Option("move:stay", "Move", {"Direction": 4}),
		Option("attack:3:melee", "Attack", {"Style": 0, "Target": 3}),
		Option("attack:5:range", "Attack", {"Style": 1, "Target": 5}),
		Option("use:0", "Use", {"InventoryItem": 0}),
		Option("destroy:0", "Destroy", {"InventoryItem": 0}),
		Option("sell:0:10", "Sell", {"InventoryItem": 0, "Price": 9}),
		Option("sell:0:50", "Sell", {"InventoryItem": 0, "Price": 49}),
		Option("buy:4", "Buy", {"MarketItem": 4}),
		Option("buy:6", "Buy", {"MarketItem": 6}),
		Option("give:0:3", "Give", {"InventoryItem": 0, "Target": 3}),
		Option("give:0:5", "Give", {"InventoryItem": 0, "Target": 5}),
		Option("give_gold:3:1", "GiveGold", {"Price": 0, "Target": 3}),
		Option("give_gold:5:1", "GiveGold", {"Price": 0, "Target": 5}),
	)


def full_snapshot(**overrides) -> Snapshot:
	values = {
		"options": full_menu(),
		"market": (Listing(4, 5, 3, 4), Listing(6, 6, 1, 2)),
	}
	values.update(overrides)
	return make_snapshot(**values)
