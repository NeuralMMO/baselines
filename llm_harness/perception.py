"""Compile a Neural MMO observation into the ``state`` a decision model reads.

Pure: every function here takes plain dataclasses and returns strings, tuples
or JSON-ready dicts. The nmmo-specific extraction lives in
``llm_harness.adapter`` so this module stays importable in the fast test lane
(no nmmo, torch or transformers).

The state is deliberately lossy. A 15x15 map, 100 entities, 12 inventory slots
and 384 market rows do not fit in a useful context window; the compiler keeps
what a player needs to choose one action this tick.

``to_state`` is the production path: a nested dict with the names the
questions point at (``you.health``, ``legal.move``, ``task.text``).
``render_prompt`` is the same information as prose, for humans reading a log.
"""

from dataclasses import dataclass

DIRECTIONS = ("north", "south", "east", "west", "stay")
STYLES = ("melee", "range", "mage")

MAP_RADIUS = 7
MAP_WIDTH = 2 * MAP_RADIUS + 1

MAP_LEGEND = "@=you .=grass ~=water #=stone T=tree o=ore f=foliage ?=unknown space=out of bounds"

# nmmo.lib.material indices -> one character. Keep in sync with material.py.
GLYPHS = {
	0: " ",
	1: "~",
	2: ".",
	3: "%",
	4: "f",
	5: "#",
	6: "s",
	7: "o",
	8: "u",
	9: "T",
	10: "F",
	11: "C",
	12: "w",
	13: "h",
	14: "~",
	15: "F",
}

# nmmo.systems.item.ITEM_TYPE_ID -> name. Keep in sync with item.py.
ITEM_NAMES = {
	2: "hat",
	3: "top",
	4: "bottom",
	5: "spear",
	6: "bow",
	7: "wand",
	8: "rod",
	9: "gloves",
	10: "pickaxe",
	11: "axe",
	12: "chisel",
	13: "whetstone",
	14: "arrow",
	15: "runes",
	16: "ration",
	17: "potion",
}


@dataclass(frozen=True)
class Entity:
	"""One row of the observation's entity array.

	``index`` is the row index, which is what Attack/Give/GiveGold targets take.
	It is not the entity id.
	"""

	index: int
	entity_id: int
	kind: str
	dr: int
	dc: int
	health: int
	food: int
	water: int
	item_level: int

	@property
	def distance(self) -> int:
		"""Chebyshev distance in tiles."""
		return max(abs(self.dr), abs(self.dc))


@dataclass(frozen=True)
class Item:
	"""One inventory slot."""

	slot: int
	type_id: int
	level: int
	quantity: int
	equipped: bool

	@property
	def name(self) -> str:
		"""Human-readable item type."""
		return ITEM_NAMES.get(self.type_id, f"item{self.type_id}")


@dataclass(frozen=True)
class Listing:
	"""One affordable market row."""

	index: int
	type_id: int
	level: int
	price: int

	@property
	def name(self) -> str:
		"""Human-readable item type."""
		return ITEM_NAMES.get(self.type_id, f"item{self.type_id}")


@dataclass(frozen=True)
class Option:
	"""One legal action, addressed by a short stable id."""

	option_id: str
	head: str
	args: dict[str, int]


@dataclass(frozen=True)
class Snapshot:
	"""Everything the prompt compiler needs from one agent's observation."""

	agent_id: int
	tick: int
	horizon: int
	health: int
	food: int
	water: int
	gold: int
	task_text: str
	task_progress: float
	task_completed: bool
	reward: float
	tiles: tuple[int, ...]
	entities: tuple[Entity, ...]
	inventory: tuple[Item, ...]
	market: tuple[Listing, ...]
	options: tuple[Option, ...]
	history: tuple[str, ...] = ()


def render_map(tiles: tuple[int, ...]) -> str:
	"""Draw the 15x15 window with ``@`` at the agent's own tile."""
	expected = MAP_WIDTH * MAP_WIDTH
	if len(tiles) != expected:
		raise ValueError(f"render_map expects {expected} material ids, got {len(tiles)}")

	lines = []
	for row in range(MAP_WIDTH):
		chars = []
		for col in range(MAP_WIDTH):
			if row == MAP_RADIUS and col == MAP_RADIUS:
				chars.append("@")
			else:
				chars.append(GLYPHS.get(int(tiles[row * MAP_WIDTH + col]), "?"))
		lines.append("".join(chars))
	return "\n".join(lines)


def render_entities(entities: tuple[Entity, ...], limit: int = 20) -> str:
	"""List entities nearest first, with the action-target index."""
	if not entities:
		return "none in view"
	rows = []
	for entity in entities[:limit]:
		rows.append(
			f"[{entity.index}] {entity.kind} d=({entity.dr:+d},{entity.dc:+d}) "
			f"hp={entity.health} food={entity.food} water={entity.water} "
			f"lvl={entity.item_level}"
		)
	return "\n".join(rows)


def render_inventory(inventory: tuple[Item, ...]) -> str:
	"""List inventory slots with the slot index used by Use/Sell/Destroy."""
	if not inventory:
		return "empty"
	rows = []
	for item in inventory:
		suffix = " (equipped)" if item.equipped else ""
		rows.append(f"[{item.slot}] {item.name} lvl={item.level} qty={item.quantity}{suffix}")
	return "\n".join(rows)


def render_market(market: tuple[Listing, ...], gold: int, limit: int = 8) -> str:
	"""List the cheapest affordable listings with their buy index."""
	affordable = sorted(
		(listing for listing in market if listing.price <= gold),
		key=lambda listing: (listing.price, listing.index),
	)
	if not affordable:
		return "nothing you can afford"
	rows = [
		f"[{listing.index}] {listing.name} lvl={listing.level} price={listing.price}g"
		for listing in affordable[:limit]
	]
	return "\n".join(rows)


def render_options(options: tuple[Option, ...]) -> str:
	"""List legal option ids, one per line."""
	if not options:
		return "(none; the environment will apply Stay)"
	return "\n".join(option.option_id for option in options)


def render_prompt(snapshot: Snapshot) -> str:
	"""Compile one tick of one agent into a prompt."""
	task = snapshot.task_text.strip() or "(no task assigned)"
	progress = f"{snapshot.task_progress:.0%}"
	state = "complete" if snapshot.task_completed else f"progress {progress}"
	history = "\n".join(snapshot.history[-6:]) or "none"

	return f"""Neural MMO, tick {snapshot.tick}/{snapshot.horizon}, agent {snapshot.agent_id}.
Goal: {task} [{state}]
Vitals: health={snapshot.health} food={snapshot.food} water={snapshot.water} gold={snapshot.gold}
Reward last tick: {snapshot.reward:+.3f}

Local map (15x15, {MAP_LEGEND}):
{render_map(snapshot.tiles)}

Entities (bracket = target index for attack/give; d = offset from you):
{render_entities(snapshot.entities)}

Inventory (bracket = slot index for use/sell/destroy/give):
{render_inventory(snapshot.inventory)}

Market (bracket = buy index; only listings you can afford):
{render_market(snapshot.market, snapshot.gold)}

Last actions:
{history}

Legal actions (one per head per tick):
{render_options(snapshot.options)}

Respond with JSON only: {{"actions": ["<option id>", ...]}}. Use [] to stay put."""


def legal_view(options: tuple[Option, ...]) -> dict:
	"""The legal menu, grouped the way the questions ask about it.

	One representation feeds both ``to_state`` and ``llm_harness.questions``,
	so the state the model reads and the criteria it answers cannot drift.
	Empty groups are omitted: a question is only asked when it has options.
	"""
	view: dict[str, list] = {}
	move = [option.option_id.split(":")[1] for option in options if option.head == "Move"]
	if move:
		view["move"] = move

	attacks = [option.option_id.split(":")[1:] for option in options if option.head == "Attack"]
	targets = sorted({int(target) for target, _style in attacks})
	styles = sorted({style for _target, style in attacks})
	if targets:
		view["attack_targets"] = targets
		view["attack_styles"] = styles

	use = [option.args["InventoryItem"] for option in options if option.head == "Use"]
	if use:
		view["use"] = use

	destroy = [option.args["InventoryItem"] for option in options if option.head == "Destroy"]
	if destroy:
		view["destroy"] = destroy

	sell = [
		{"slot": option.args["InventoryItem"], "gold": int(option.option_id.split(":")[2])}
		for option in options
		if option.head == "Sell"
	]
	if sell:
		view["sell"] = sell

	buy = [option.args["MarketItem"] for option in options if option.head == "Buy"]
	if buy:
		view["buy"] = buy

	give = [
		{"slot": option.args["InventoryItem"], "target": option.args["Target"]}
		for option in options
		if option.head == "Give"
	]
	if give:
		view["give"] = give

	give_gold = [
		{"target": option.args["Target"], "gold": int(option.option_id.split(":")[2])}
		for option in options
		if option.head == "GiveGold"
	]
	if give_gold:
		view["give_gold"] = give_gold

	return view


def to_state(snapshot: Snapshot, *, entity_limit: int = 20) -> dict:
	"""Build the JSON ``state`` for a System One request.

	The result is ``json.dumps``-able and uses the names the questions point
	at, so ``instructions`` can say ``you.health`` or ``legal.move`` and mean
	it. Task text is carried out of band: the observation only has its
	embedding, never the words.
	"""
	return {
		"tick": snapshot.tick,
		"horizon": snapshot.horizon,
		"ticks_left": max(snapshot.horizon - snapshot.tick, 0),
		"you": {
			"agent_id": snapshot.agent_id,
			"health": snapshot.health,
			"food": snapshot.food,
			"water": snapshot.water,
			"gold": snapshot.gold,
		},
		"task": {
			"text": snapshot.task_text.strip(),
			"progress": round(float(snapshot.task_progress), 3),
			"complete": bool(snapshot.task_completed),
		},
		"reward_last_tick": round(float(snapshot.reward), 3),
		"map": {
			"radius": MAP_RADIUS,
			"legend": MAP_LEGEND,
			"rows": render_map(snapshot.tiles).splitlines(),
		},
		"entities": [_entity_state(entity) for entity in snapshot.entities[:entity_limit]],
		"inventory": [item_state(item) for item in snapshot.inventory],
		"market": [listing_state(listing) for listing in snapshot.market],
		"legal": legal_view(snapshot.options),
		"history": list(snapshot.history[-8:]),
	}


def _entity_state(entity: Entity) -> dict:
	return {
		"target": entity.index,
		"kind": entity.kind,
		"distance": entity.distance,
		"dr": entity.dr,
		"dc": entity.dc,
		"health": entity.health,
		"food": entity.food,
		"water": entity.water,
		"item_level": entity.item_level,
	}


def item_state(item: Item) -> dict:
	"""The JSON shape of one inventory item, shared by ``to_state`` and ``frame``."""
	return {
		"slot": item.slot,
		"item": item.name,
		"level": item.level,
		"quantity": item.quantity,
		"equipped": item.equipped,
	}


def listing_state(listing: Listing) -> dict:
	"""The JSON shape of one market listing, shared by ``to_state`` and ``frame``."""
	return {
		"buy_index": listing.index,
		"item": listing.name,
		"level": listing.level,
		"price": listing.price,
	}
