"""Turn a legal menu into typed System One questions, and the answers back into
one environment action.

Pure: no nmmo import, no HTTP. ``build_questions`` reads the same
``perception.legal_view`` that the state carries, so every choice criterion is
an option the masks already allow. ``compose_action`` reads the answers and
returns the head/args dict ``env.step`` expects.

This is the decision-model path, and it is deliberately not a prompt. A System
One model never writes text: it answers named questions against ``state``, and
the schema confines each answer to the criteria it was given. Composing the
answers is therefore ordinary code, and an illegal action is impossible unless
the menu itself is wrong.

One request per agent per tick. The questions are independent, so they run in
parallel on the service side and one round trip covers the whole tick.
"""

from collections.abc import Mapping

from llm_harness.actions import action_for, fallback
from llm_harness.perception import Entity, Item, Listing, Snapshot, legal_view

HEAD_DESCRIPTIONS = {
	"move": "Step one tile to a neighbouring square",
	"attack": "Attack an entity in view",
	"use": "Consume or equip an item from inventory",
	"sell": "List an inventory item on the market for gold",
	"buy": "Buy a market listing you can afford",
	"give": "Hand an inventory item to an entity",
	"give_gold": "Hand gold to an entity",
	"destroy": "Destroy an item in inventory",
	"stay": "Do nothing this tick",
}

#: ``legal_view`` groups Attack under two keys, so map back to one head name.
HEAD_BY_LEGAL_KEY = {
	"move": "move",
	"attack_targets": "attack",
	"attack_styles": "attack",
	"use": "use",
	"sell": "sell",
	"buy": "buy",
	"give": "give",
	"give_gold": "give_gold",
	"destroy": "destroy",
}

ACTION_QUESTION = "action"
MOVE_QUESTION = "move_direction"
ATTACK_TARGET_QUESTION = "attack_target"
ATTACK_STYLE_QUESTION = "attack_style"
USE_QUESTION = "use_item"
SELL_ITEM_QUESTION = "sell_item"
SELL_PRICE_QUESTION = "sell_price"
BUY_QUESTION = "buy_item"
GIVE_ITEM_QUESTION = "give_item"
GIVE_TARGET_QUESTION = "give_target"
GIVE_GOLD_TARGET_QUESTION = "give_gold_target"
GIVE_GOLD_AMOUNT_QUESTION = "give_gold_amount"
DESTROY_QUESTION = "destroy_item"

STYLE_DESCRIPTIONS = {
	"melee": "Melee, with the equipped weapon or bare hands",
	"range": "Ranged, with a bow and arrows",
	"mage": "Magic, with a wand and runes",
}


def build_questions(snapshot: Snapshot) -> dict[str, dict]:
	"""Build the question battery for one agent-tick.

	A question is only asked when it has at least two possible answers: a
	one-option question is a decision the model cannot make, and the service
	rejects a choice with a single criterion. ``compose_action`` fills those
	in from the menu instead.
	"""
	legal = legal_view(snapshot.options)
	if not legal:
		return {}

	heads = {HEAD_BY_LEGAL_KEY[key]: HEAD_DESCRIPTIONS[HEAD_BY_LEGAL_KEY[key]] for key in legal}
	heads["stay"] = HEAD_DESCRIPTIONS["stay"]

	questions: dict[str, dict] = {
		ACTION_QUESTION: _choice_question(
			"Which action should `you` take this tick? Pick what best advances "
			"`task.text` while keeping `you` alive. Only the listed heads have a "
			"legal action right now.",
			heads,
		)
	}

	entities = {entity.index: entity for entity in snapshot.entities}
	items = {item.slot: item for item in snapshot.inventory}
	listings = {listing.index: listing for listing in snapshot.market}

	_add(
		questions,
		MOVE_QUESTION,
		"`you` is the @ in the centre of `map.rows`. Which direction should `you` "
		"step? Only the directions in `legal.move` are possible.",
		{
			direction: "Do not move this tick" if direction == "stay" else f"Step {direction}"
			for direction in legal.get("move", [])
		},
	)
	_add(
		questions,
		ATTACK_TARGET_QUESTION,
		"Which entity in `entities` should `you` attack?",
		{
			str(target): _entity_description(entities, target)
			for target in legal.get("attack_targets", [])
		},
	)
	_add(
		questions,
		ATTACK_STYLE_QUESTION,
		"With which combat style should `you` attack? Only the styles in "
		"`legal.attack_styles` are possible.",
		{style: STYLE_DESCRIPTIONS.get(style, style) for style in legal.get("attack_styles", [])},
	)
	_add(
		questions,
		USE_QUESTION,
		"Which item should `you` use? Only the slots in `legal.use` are possible.",
		{str(slot): _item_description(items, slot) for slot in legal.get("use", [])},
	)
	_add(
		questions,
		DESTROY_QUESTION,
		"Which item should `you` destroy? Only the slots in `legal.destroy` are possible.",
		{str(slot): _item_description(items, slot) for slot in legal.get("destroy", [])},
	)

	sell = legal.get("sell", [])
	_add(
		questions,
		SELL_ITEM_QUESTION,
		"Which inventory slot should `you` sell?",
		{
			str(slot): _item_description(items, slot)
			for slot in sorted({row["slot"] for row in sell})
		},
	)
	_add(
		questions,
		SELL_PRICE_QUESTION,
		"For how much gold should `you` list the item?",
		{str(gold): f"List for {gold} gold" for gold in sorted({row["gold"] for row in sell})},
	)

	_add(
		questions,
		BUY_QUESTION,
		"Which market listing should `you` buy?",
		{str(index): _listing_description(listings, index) for index in legal.get("buy", [])},
	)

	give = legal.get("give", [])
	_add(
		questions,
		GIVE_ITEM_QUESTION,
		"Which inventory slot should `you` give away?",
		{
			str(slot): _item_description(items, slot)
			for slot in sorted({row["slot"] for row in give})
		},
	)
	_add(
		questions,
		GIVE_TARGET_QUESTION,
		"To which entity should `you` give the item?",
		{
			str(target): _entity_description(entities, target)
			for target in sorted({row["target"] for row in give})
		},
	)

	give_gold = legal.get("give_gold", [])
	_add(
		questions,
		GIVE_GOLD_TARGET_QUESTION,
		"To which entity should `you` give gold?",
		{
			str(target): _entity_description(entities, target)
			for target in sorted({row["target"] for row in give_gold})
		},
	)
	_add(
		questions,
		GIVE_GOLD_AMOUNT_QUESTION,
		"How much gold should `you` give?",
		{str(gold): f"Give {gold} gold" for gold in sorted({row["gold"] for row in give_gold})},
	)

	return questions


def compose_action(answers: Mapping[str, Mapping], snapshot: Snapshot) -> dict[str, dict[str, int]]:
	"""Turn a response's answers into the action ``env.step`` expects.

	Every branch ends by looking the id up in the menu, so an answer the menu
	does not contain, a refusal, or a missing answer all fall back to Stay
	rather than to a silently dropped action.
	"""
	legal = legal_view(snapshot.options)
	menu = {option.option_id: option for option in snapshot.options}

	head = _answer_choice(answers, ACTION_QUESTION)
	if head is None:
		return fallback(snapshot.options)

	option_id = _option_id(answers, legal, head)
	option = menu.get(option_id) if option_id else None
	if option is None:
		return fallback(snapshot.options)
	return action_for(option)


def _option_id(answers: Mapping[str, Mapping], legal: dict, head: str) -> str | None:
	if head == "stay":
		return "move:stay"
	if head == "move":
		direction = _answer_choice(answers, MOVE_QUESTION) or _only(legal.get("move", []))
		return f"move:{direction}"
	if head == "attack":
		target = _answer_choice(answers, ATTACK_TARGET_QUESTION) or _only(
			[str(value) for value in legal.get("attack_targets", [])]
		)
		style = _answer_choice(answers, ATTACK_STYLE_QUESTION) or _only(
			legal.get("attack_styles", [])
		)
		return f"attack:{target}:{style}"
	if head == "use":
		slot = _answer_choice(answers, USE_QUESTION) or _only(
			[str(value) for value in legal.get("use", [])]
		)
		return f"use:{slot}"
	if head == "destroy":
		slot = _answer_choice(answers, DESTROY_QUESTION) or _only(
			[str(value) for value in legal.get("destroy", [])]
		)
		return f"destroy:{slot}"
	if head == "sell":
		sell = legal.get("sell", [])
		slot = _answer_choice(answers, SELL_ITEM_QUESTION) or _only(
			[str(row["slot"]) for row in sell]
		)
		gold = _answer_choice(answers, SELL_PRICE_QUESTION) or _only(
			[str(row["gold"]) for row in sell]
		)
		return f"sell:{slot}:{gold}"
	if head == "buy":
		row = _answer_choice(answers, BUY_QUESTION) or _only(
			[str(value) for value in legal.get("buy", [])]
		)
		return f"buy:{row}"
	if head == "give":
		give = legal.get("give", [])
		slot = _answer_choice(answers, GIVE_ITEM_QUESTION) or _only(
			[str(row["slot"]) for row in give]
		)
		target = _answer_choice(answers, GIVE_TARGET_QUESTION) or _only(
			[str(row["target"]) for row in give]
		)
		return f"give:{slot}:{target}"
	if head == "give_gold":
		give_gold = legal.get("give_gold", [])
		target = _answer_choice(answers, GIVE_GOLD_TARGET_QUESTION) or _only(
			[str(row["target"]) for row in give_gold]
		)
		gold = _answer_choice(answers, GIVE_GOLD_AMOUNT_QUESTION) or _only(
			[str(row["gold"]) for row in give_gold]
		)
		return f"give_gold:{target}:{gold}"
	return None


def _answer_choice(answers: Mapping[str, Mapping], name: str) -> str | None:
	"""The selected criterion for one question, if the model answered it."""
	answer = answers.get(name)
	if not isinstance(answer, Mapping):
		return None
	value = answer.get("choice")
	return str(value) if isinstance(value, str) else None


def _only(values: list[str]) -> str | None:
	"""The single value of a one-option question, which is never asked."""
	return values[0] if len(values) == 1 else None


def _add(
	questions: dict[str, dict], name: str, instructions: str, criteria: dict[str, str]
) -> None:
	if len(criteria) >= 2:
		questions[name] = _choice_question(instructions, criteria)


def _choice_question(instructions: str, criteria: dict[str, str]) -> dict:
	return {"type": "choice", "instructions": instructions, "criteria": criteria}


def _entity_description(entities: Mapping[int, Entity], target: int) -> str:
	entity = entities.get(target)
	if entity is None:
		return f"Entity at target index {target}"
	return (
		f"{entity.kind} at distance {entity.distance}, offset ({entity.dr:+d},{entity.dc:+d}), "
		f"health {entity.health}, item level {entity.item_level}"
	)


def _item_description(items: Mapping[int, Item], slot: int) -> str:
	item = items.get(slot)
	if item is None:
		return f"Item in slot {slot}"
	suffix = ", equipped" if item.equipped else ""
	return f"{item.name} level {item.level}, quantity {item.quantity}{suffix}"


def _listing_description(listings: Mapping[int, Listing], index: int) -> str:
	listing = listings.get(index)
	if listing is None:
		return f"Listing {index}"
	return f"{listing.name} level {listing.level} for {listing.price} gold"
