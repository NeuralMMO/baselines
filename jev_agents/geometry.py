"""Grid helpers: Jevler2-style position text and BFS path finding on the terrain grid.

Pure. ``terrain`` is any row-indexable grid of nmmo material ids (a numpy array in the
game, nested lists in tests).
"""

import math
from collections import deque

from jev_agents.rules import STEPS, passable

COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
MOVES = tuple((name, delta) for name, delta in STEPS.items() if name != "stay")


def tiles(a: tuple[int, int], b: tuple[int, int]) -> int:
	"""Rounded straight-line distance in tiles (Jevler2's "t")."""
	return round(math.hypot(b[0] - a[0], b[1] - a[1]))


def chebyshev(a, b) -> int:
	return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def bearing(a, b) -> int:
	"""Degrees clockwise from north (rows grow southwards)."""
	dr, dc = b[0] - a[0], b[1] - a[1]
	return round(math.degrees(math.atan2(dc, -dr)) + 360) % 360


def compass(a, b) -> str:
	if a == b:
		return "here"
	return COMPASS[int(((bearing(a, b) + 22.5) % 360) // 45)]


def pos_text(a, b) -> str:
	"""Jevler2 format: distance@bearing, or "here"."""
	if a == b:
		return "here"
	return f"{tiles(a, b)}@{bearing(a, b)}"


def walkable(terrain, pos) -> bool:
	r, c = pos
	if r < 0 or c < 0 or r >= len(terrain) or c >= len(terrain[0]):
		return False
	return passable(int(terrain[r][c]))


def bfs(terrain, start, goals, blocked=frozenset(), max_nodes: int = 8000):
	"""Shortest path on walkable tiles from ``start`` to any tile in ``goals``.

	Returns the tiles after ``start`` (empty when already on a goal), or ``None``.
	``blocked`` tiles (other entities) stop the path except when they are a goal.
	"""
	goals = set(goals)
	if start in goals:
		return []
	prev = {start: None}
	queue = deque([start])
	found = None
	while queue and found is None and len(prev) < max_nodes:
		cur = queue.popleft()
		for _name, (dr, dc) in MOVES:
			nxt = (cur[0] + dr, cur[1] + dc)
			if nxt in prev or not walkable(terrain, nxt):
				continue
			if nxt in blocked and nxt not in goals:
				continue
			prev[nxt] = cur
			if nxt in goals:
				found = nxt
				break
			queue.append(nxt)
	if found is None:
		return None
	path = []
	node = found
	while node != start:
		path.append(node)
		node = prev[node]
	path.reverse()
	return path


def direction(a, b) -> str:
	"""The move name for one step from ``a`` to the adjacent tile ``b``."""
	delta = (b[0] - a[0], b[1] - a[1])
	for name, step in STEPS.items():
		if step == delta:
			return name
	raise ValueError(f"{b} is not next to {a}")


def neighbours(pos):
	return [(pos[0] + dr, pos[1] + dc) for _name, (dr, dc) in MOVES]


def ring(center, radius: int):
	"""Tiles within Chebyshev ``radius`` of ``center``."""
	r, c = center
	return [
		(r + dr, c + dc) for dr in range(-radius, radius + 1) for dc in range(-radius, radius + 1)
	]
