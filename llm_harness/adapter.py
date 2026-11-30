"""Extract a plain ``Snapshot`` from a live nmmo environment.

This is the only module in ``llm_harness`` that imports nmmo. Keep prompt and
action logic in the pure modules so the fast lane can test it without the
simulator.
"""

from collections.abc import Sequence

from nmmo.core.tile import TileState
from nmmo.systems.item import ItemState

from llm_harness.actions import options_from_masks
from llm_harness.perception import Entity, Item, Listing, Snapshot

TILE_COLS = TileState.State.attr_name_to_col
ITEM_COLS = ItemState.State.attr_name_to_col


def snapshot(
	env,
	agent_id: int,
	observations: dict,
	*,
	task_text: str = "",
	task_progress: float = 0.0,
	task_completed: bool = False,
	reward: float = 0.0,
	history: Sequence[str] = (),
) -> Snapshot:
	"""Build a Snapshot from one agent's observation.

	``observations`` is the dict returned by ``env.reset``/``env.step``. ``env``
	is used only for the named ``env.obs[agent_id]`` helpers, which avoid
	hard-coding the entity and item column layouts here.
	"""
	view = env.obs[agent_id]
	me = view.entity(agent_id)
	if me is None:
		raise ValueError(f"agent {agent_id} is not in its own observation; it is probably dead")

	agent_obs = observations[agent_id]
	entities = _entities(view, me)
	gold = int(me.gold)
	market = _market(view, gold)
	options = options_from_masks(
		agent_obs["ActionTargets"],
		targets=[entity.index for entity in entities],
		market_rows=[listing.index for listing in market],
	)

	return Snapshot(
		agent_id=int(agent_id),
		tick=int(agent_obs["CurrentTick"]),
		horizon=int(env.config.HORIZON),
		health=int(me.health),
		food=int(me.food),
		water=int(me.water),
		gold=gold,
		task_text=task_text,
		task_progress=float(task_progress),
		task_completed=bool(task_completed),
		reward=float(reward),
		tiles=_tiles(view),
		entities=entities,
		inventory=_inventory(view),
		market=market,
		options=options,
		history=tuple(history),
	)


def _tiles(view) -> tuple[int, ...]:
	"""Material ids from the cached window array, row-major."""
	column = TILE_COLS["material_id"]
	return tuple(int(value) for value in view.tiles[:, column])


def _entities(view, me) -> tuple[Entity, ...]:
	entities = []
	for index, entity_id in enumerate(view.entities.ids):
		if entity_id == 0:
			continue
		entity = view.entity(int(entity_id))
		if entity is None:
			continue
		entities.append(
			Entity(
				index=index,
				entity_id=int(entity.id),
				kind=(
					"you"
					if int(entity.id) == int(me.id)
					else ("player" if entity.npc_type == 0 else "npc")
				),
				dr=int(entity.row) - int(me.row),
				dc=int(entity.col) - int(me.col),
				health=int(entity.health),
				food=int(entity.food),
				water=int(entity.water),
				item_level=int(entity.item_level),
			)
		)
	entities.sort(key=lambda entity: (entity.distance, entity.entity_id))
	return tuple(entities)


def _inventory(view) -> tuple[Item, ...]:
	if view.inventory is None:
		return ()
	items = []
	for slot in range(view.inventory.len):
		row = view.inventory.values[slot]
		items.append(
			Item(
				slot=slot,
				type_id=int(row[ITEM_COLS["type_id"]]),
				level=int(row[ITEM_COLS["level"]]),
				quantity=int(row[ITEM_COLS["quantity"]]),
				equipped=bool(row[ITEM_COLS["equipped"]]),
			)
		)
	return tuple(items)


def _market(view, gold: int, limit: int = 12) -> tuple[Listing, ...]:
	if view.market is None:
		return ()
	listings = []
	for index in range(view.market.len):
		row = view.market.values[index]
		price = int(row[ITEM_COLS["listed_price"]])
		if price <= 0 or price > gold:
			continue
		listings.append(
			Listing(
				index=index,
				type_id=int(row[ITEM_COLS["type_id"]]),
				level=int(row[ITEM_COLS["level"]]),
				price=price,
			)
		)
	listings.sort(key=lambda listing: (listing.price, listing.index))
	return tuple(listings[:limit])
