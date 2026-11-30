"""Enumerate the legal actions as a short menu, and turn a menu entry back into
an environment action.

Pure: no nmmo import. ``options_from_masks`` takes the plain ``ActionTargets``
dict of 0/1 arrays and returns the legal menu; ``build_action`` and
``validate_action`` map ids back to the head/args dict ``env.step`` expects.

The menu is the safety net for a decision model. ``llm_harness.questions``
uses the option ids as choice criteria, so the model can only ever return
something the masks already allowed. The environment silently discards
anything else, so that constraint is what keeps a bad answer cheap.
"""

from collections.abc import Iterable, Mapping, Sequence

from llm_harness.perception import DIRECTIONS, STYLES, Option

STAY = {"Move": {"Direction": 4}}

# Price indices are 0-based and map to gold = index + 1.
DEFAULT_SELL_PRICES = (9, 49, 98)  # 10g, 50g, 99g
DEFAULT_GIVE_GOLD_PRICES = (0,)  # 1g

# Heads in the order the prompt and the questions list them.
HEAD_ORDER = ("Move", "Attack", "Use", "Sell", "Buy", "Give", "GiveGold", "Destroy")


def options_from_masks(
	masks: Mapping[str, Mapping[str, Sequence[int]]],
	*,
	targets: Sequence[int] | None = None,
	market_rows: Sequence[int] | None = None,
	max_targets: int = 8,
	max_give_items: int = 3,
	max_give_targets: int = 3,
	max_sell_items: int = 4,
	max_buy: int = 12,
	sell_prices: Sequence[int] = DEFAULT_SELL_PRICES,
	give_gold_prices: Sequence[int] = DEFAULT_GIVE_GOLD_PRICES,
) -> tuple[Option, ...]:
	"""Enumerate the legal actions as short, stable ids.

	``targets`` and ``market_rows`` are row indices ordered by preference
	(nearest entity, cheapest listing). Without them the raw mask order is
	used, which is arbitrary and may truncate the useful options.
	"""
	options = _move_options(masks)
	options += _attack_options(masks, targets, max_targets)
	options += _use_options(masks)
	options += _destroy_options(masks)
	options += _sell_options(masks, max_sell_items, sell_prices)
	options += _buy_options(masks, market_rows, max_buy)
	options += _give_options(masks, targets, max_give_items, max_give_targets)
	options += _give_gold_options(masks, targets, max_give_targets, give_gold_prices)
	return tuple(options)


def _move_options(masks) -> list[Option]:
	direction_mask = masks.get("Move", {}).get("Direction")
	if direction_mask is None:
		return []
	return [
		Option(f"move:{DIRECTIONS[direction]}", "Move", {"Direction": direction})
		for direction, allowed in enumerate(direction_mask)
		if allowed
	]


def _attack_options(masks, targets, max_targets) -> list[Option]:
	attack = masks.get("Attack")
	if attack is None:
		return []
	target_mask = attack["Target"]
	order = targets if targets is not None else range(len(target_mask) - 1)
	styles = [style for style, allowed in enumerate(attack["Style"]) if allowed]
	return [
		Option(f"attack:{target}:{STYLES[style]}", "Attack", {"Style": style, "Target": target})
		for target in _allowed_rows(order, target_mask, max_targets)
		for style in styles
	]


def _use_options(masks) -> list[Option]:
	use = masks.get("Use", {}).get("InventoryItem")
	if use is None:
		return []
	return [
		Option(f"use:{slot}", "Use", {"InventoryItem": slot})
		for slot, allowed in enumerate(use[:-1])
		if allowed
	]


def _destroy_options(masks) -> list[Option]:
	destroy = masks.get("Destroy", {}).get("InventoryItem")
	if destroy is None:
		return []
	return [
		Option(f"destroy:{slot}", "Destroy", {"InventoryItem": slot})
		for slot, allowed in enumerate(destroy[:-1])
		if allowed
	]


def _sell_options(masks, max_sell_items, sell_prices) -> list[Option]:
	sell = masks.get("Sell")
	if sell is None:
		return []
	slots = _allowed_rows(
		range(len(sell["InventoryItem"]) - 1), sell["InventoryItem"], max_sell_items
	)
	prices = [price for price in sell_prices if 0 <= price < len(sell.get("Price", ()))]
	return [
		Option(f"sell:{slot}:{price + 1}", "Sell", {"InventoryItem": slot, "Price": price})
		for slot in slots
		for price in prices
	]


def _buy_options(masks, market_rows, max_buy) -> list[Option]:
	buy = masks.get("Buy", {}).get("MarketItem")
	if buy is None:
		return []
	order = market_rows if market_rows is not None else range(len(buy) - 1)
	return [
		Option(f"buy:{row}", "Buy", {"MarketItem": row})
		for row in _allowed_rows(order, buy, max_buy)
	]


def _give_options(masks, targets, max_give_items, max_give_targets) -> list[Option]:
	give = masks.get("Give")
	if give is None:
		return []
	slots = _allowed_rows(
		range(len(give["InventoryItem"]) - 1), give["InventoryItem"], max_give_items
	)
	give_targets = _allowed_rows(
		targets if targets is not None else range(len(give["Target"]) - 1),
		give["Target"],
		max_give_targets,
	)
	return [
		Option(f"give:{slot}:{target}", "Give", {"InventoryItem": slot, "Target": target})
		for slot in slots
		for target in give_targets
	]


def _give_gold_options(masks, targets, max_give_targets, give_gold_prices) -> list[Option]:
	give_gold = masks.get("GiveGold")
	if give_gold is None:
		return []
	give_targets = _allowed_rows(
		targets if targets is not None else range(len(give_gold["Target"]) - 1),
		give_gold["Target"],
		max_give_targets,
	)
	prices = [price for price in give_gold_prices if 0 <= price < len(give_gold.get("Price", ()))]
	return [
		Option(f"give_gold:{target}:{price + 1}", "GiveGold", {"Price": price, "Target": target})
		for target in give_targets
		for price in prices
	]


def _allowed_rows(rows: Iterable[int], mask: Sequence[int], limit: int) -> list[int]:
	"""First ``limit`` rows that are in range and allowed by the mask."""
	chosen = []
	for row in rows:
		if 0 <= row < len(mask) and mask[row]:
			chosen.append(int(row))
			if len(chosen) >= limit:
				break
	return chosen


def action_for(option: Option) -> dict[str, dict[str, int]]:
	"""The ``env.step`` entry for one menu option."""
	return {option.head: dict(option.args)}


def option_id_for(action: Mapping[str, Mapping[str, int]], options: Sequence[Option]) -> str | None:
	"""The menu id matching an action, for logging. ``None`` when it is not in the menu."""
	for option in options:
		if option.head in action and dict(action[option.head]) == option.args:
			return option.option_id
	return None


def build_action(
	option_ids: Iterable[str], options: Mapping[str, Option]
) -> dict[str, dict[str, int]]:
	"""Map ids to a head->args dict. Later ids win for the same head."""
	action: dict[str, dict[str, int]] = {}
	for option_id in option_ids:
		option = options.get(option_id)
		if option is not None:
			action[option.head] = dict(option.args)
	return action


def validate_action(
	action: Mapping[str, Mapping[str, int]],
	options: Sequence[Option],
) -> dict[str, dict[str, int]]:
	"""Keep only (head, args) pairs the menu offers; fall back to Stay."""
	legal = {(option.head, tuple(sorted(option.args.items()))) for option in options}
	clean: dict[str, dict[str, int]] = {}
	for head, args in action.items():
		if (head, tuple(sorted(args.items()))) in legal:
			clean[head] = dict(args)
	return clean or fallback(options)


def fallback(options: Sequence[Option]) -> dict[str, dict[str, int]]:
	"""Stay if the menu allows it, otherwise the first legal option."""
	for option in options:
		if option.head == "Move" and option.args == {"Direction": 4}:
			return {"Move": {"Direction": 4}}
	if options:
		return action_for(options[0])
	return {}
