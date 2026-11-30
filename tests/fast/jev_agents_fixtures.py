"""Shared builders for the jev_agents tests: a small terrain grid, views and a board.

Not a test module: pytest imports it as a plain helper beside the tests.
"""

from jev_agents import config as config_mod
from jev_agents import rules as R
from jev_agents.board import Board
from jev_agents.decision_log import MemoryLog
from jev_agents.view import Being, Body, Thing, View
from llm_harness.perception import Option

SIZE = 24


def make_terrain(features: dict | None = None):
	"""A grass grid with a stone border; ``features`` maps (row, col) to a material."""
	grid = [[R.GRASS] * SIZE for _ in range(SIZE)]
	for i in range(SIZE):
		grid[0][i] = grid[SIZE - 1][i] = grid[i][0] = grid[i][SIZE - 1] = R.STONE
	for (r, c), mat in (features or {}).items():
		grid[r][c] = mat
	return grid


def moves() -> tuple:
	return tuple(Option(f"move:{d}", "Move", {"Direction": i}) for i, d in enumerate(R.DIRECTIONS))


def make_body(ent_id: int = 1, row: int = 10, col: int = 10, **kw) -> Body:
	values = {"hp": 100, "food": 80, "water": 80, "gold": 0, "levels": {"melee": 1, "fishing": 1}}
	values.update(kw)
	return Body(id=ent_id, row=row, col=col, **values)


def uses(inventory) -> tuple:
	"""The Use options the game would allow for these slots."""
	return tuple(Option(f"use:{t.slot}", "Use", {"InventoryItem": t.slot}) for t in inventory)


def make_view(me: Body, *, beings=(), inventory=(), legal=None, market=(), tick: int = 1) -> View:
	"""By default every move and every inventory slot is usable; pass ``legal`` to narrow it."""
	return View(
		tick=tick,
		me=me,
		beings=list(beings),
		inventory=list(inventory),
		market=list(market),
		legal=(*moves(), *uses(inventory)) if legal is None else tuple(legal),
	)


def make_board(terrain=None, **overrides) -> Board:
	cfg = config_mod.load()
	cfg.update(
		{
			"characters": [
				{"name": "Ada", "personality": "altruist"},
				{"name": "Bram", "personality": "greedy"},
			],
			"character_count": 2,
			"goal_text": "together, harvest 3 rations (fishing)",
		}
	)
	cfg.update(overrides)
	board = Board(cfg, MemoryLog(), terrain or make_terrain(), config_mod.personalities())
	for i, s in enumerate(board.survivors):
		s.ent_id = i + 1
	return board


def place(board: Board, views: dict, tick: int = 1) -> None:
	"""Feed one view per survivor id ("ada", "bram")."""
	board.observe(tick, views)


def npc(ent_id: int, index: int, row: int, col: int, **kw) -> Being:
	values = {"hp": 60, "level": 2, "npc_type": 3, "dmg_out": 20, "dmg_in": 10}
	values.update(kw)
	return Being(ent_id, index, "npc", row, col, **values)


def mate(ent_id: int, index: int, row: int, col: int, hp: int = 100) -> Being:
	return Being(ent_id, index, "player", row, col, hp)


def ration(slot: int = 0, level: int = 1, quantity: int = 1) -> Thing:
	return Thing(slot, "ration", level, quantity)
