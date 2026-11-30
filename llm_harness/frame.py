"""Build the JSON frames the live debug view displays.

Pure: no nmmo, no HTTP. A frame is one agent-tick, containing everything the
runner already has — the observation as the model saw it, the exact request
(``state`` and ``questions``), the exact answer, the composed action and the
timing. Nothing is added that could leak the API key: the key lives only in
``SystemOneClient`` and never reaches a ``Decision``.

The map rows come from ``render_map``, the same function that produces
``state.map.rows``, so the grid on screen and the grid the model read cannot
drift.
"""

from llm_harness.perception import MAP_RADIUS, MAP_WIDTH, Snapshot, render_map, to_state
from llm_harness.policy import Decision
from llm_harness.questions import build_questions

FRAME_KEYS = frozenset(
	{
		"action",
		"agent",
		"answers",
		"confidence",
		"entities",
		"error",
		"horizon",
		"input_tokens",
		"inventory",
		"latency_ms",
		"map",
		"market",
		"model",
		"option",
		"output_tokens",
		"questions",
		"request_sent",
		"reward",
		"source",
		"state",
		"task",
		"tick",
		"you",
	}
)


def build_frame(snapshot: Snapshot, decision: Decision) -> dict:
	"""One JSON-ready frame for the debug view.

	Rules and idle ticks never made a request. Their ``state`` and ``questions``
	are built here for display and ``request_sent`` is False, so the page does
	not imply the model saw something it did not.
	"""
	response = decision.response
	state = decision.state or to_state(snapshot)
	questions = decision.questions or build_questions(snapshot)
	return {
		"tick": snapshot.tick,
		"horizon": snapshot.horizon,
		"agent": snapshot.agent_id,
		"you": {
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
		"reward": round(float(snapshot.reward), 3),
		"map": {
			"rows": render_map(snapshot.tiles).splitlines(),
			"radius": MAP_RADIUS,
		},
		"entities": _entities(snapshot),
		"inventory": [
			{
				"slot": item.slot,
				"item": item.name,
				"level": item.level,
				"quantity": item.quantity,
				"equipped": item.equipped,
			}
			for item in snapshot.inventory
		],
		"market": [
			{
				"index": listing.index,
				"item": listing.name,
				"level": listing.level,
				"price": listing.price,
			}
			for listing in snapshot.market
		],
		"action": decision.action,
		"option": decision.option_id,
		"source": decision.source,
		"confidence": decision.confidence,
		"error": decision.error,
		"model": response.model if response else None,
		"answers": dict(response.answers) if response else {},
		"latency_ms": round(response.latency_ms, 1) if response else None,
		"input_tokens": response.input_tokens if response else 0,
		"output_tokens": response.output_tokens if response else 0,
		"state": state,
		"questions": questions,
		"request_sent": response is not None,
	}


def _entities(snapshot: Snapshot) -> list[dict]:
	"""Entity markers on the 15x15 grid, in the agent's local coordinates."""
	markers = []
	for entity in snapshot.entities:
		row = MAP_RADIUS + entity.dr
		col = MAP_RADIUS + entity.dc
		if not (0 <= row < MAP_WIDTH and 0 <= col < MAP_WIDTH):
			continue
		markers.append(
			{
				"index": entity.index,
				"kind": entity.kind,
				"row": row,
				"col": col,
				"distance": entity.distance,
				"health": entity.health,
				"item_level": entity.item_level,
			}
		)
	return markers
