"""What one survivor knows at one tick, as plain dataclasses.

Pure: ``jev_agents.world`` fills these from nmmo; tests build them by hand. Everything
the survivor layer reads about the game goes through a ``View`` and the terrain grid.
"""

from dataclasses import dataclass, field

from llm_harness.perception import Option


@dataclass
class Body:
	"""The survivor's own entity."""

	id: int
	row: int
	col: int
	hp: int
	food: int
	water: int
	gold: int
	alive: bool = True
	in_combat: bool = False
	attacker_id: int = 0
	time_alive: int = 0
	levels: dict = field(default_factory=dict)  # skill name -> level
	held: str = ""  # equipped weapon or tool name, "" for bare hands
	held_level: int = 0
	ammo: str = ""
	armor: tuple = ()  # equipped armor names
	attack: int = 0  # best-style damage before the target's defense
	defense: int = 0

	@property
	def pos(self) -> tuple[int, int]:
		return (self.row, self.col)

	@property
	def combat_level(self) -> int:
		return max((self.levels.get(s, 1) for s in ("melee", "range", "mage")), default=1)


@dataclass
class Being:
	"""Another entity in view: an NPC or a player."""

	id: int
	index: int  # row in the observation's entity array: the Attack/Give target index
	kind: str  # "npc" or "player"
	row: int
	col: int
	hp: int
	level: int = 1
	npc_type: int = 0  # 1 passive, 2 neutral, 3 hostile; 0 for players
	style: str = "melee"
	target_id: int = 0  # who it is fighting, 0 for nobody
	dmg_out: int = 0  # what one of our hits does to it (our best style)
	dmg_in: int = 0  # what one of its hits does to us

	@property
	def pos(self) -> tuple[int, int]:
		return (self.row, self.col)


@dataclass
class Thing:
	"""One inventory slot."""

	slot: int
	name: str
	level: int
	quantity: int = 1
	equipped: bool = False
	listed: bool = False


@dataclass
class Offer:
	"""One market listing the survivor can afford."""

	index: int
	name: str
	level: int
	price: int


@dataclass
class View:
	tick: int
	me: Body
	beings: list = field(default_factory=list)  # list[Being], in view, nearest first
	inventory: list = field(default_factory=list)  # list[Thing]
	market: list = field(default_factory=list)  # list[Offer], cheapest first
	legal: tuple = ()  # tuple[Option] from llm_harness.actions.options_from_masks
	inventory_space: bool = True

	def legal_ids(self) -> set:
		return {o.option_id for o in self.legal}

	def option(self, option_id: str) -> Option | None:
		for o in self.legal:
			if o.option_id == option_id:
				return o
		return None
