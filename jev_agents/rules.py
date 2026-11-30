"""Neural MMO 2.1 facts the survivor layer needs, as plain constants.

Pure: no nmmo import, so the fast tests can use it. The values mirror
``nmmo.lib.material``, ``nmmo.systems.item`` and the default config of nmmo 2.1.2;
``tests/fast/test_jev_agents_rules.py`` pins them, and ``jev_agents.world`` checks the
material and item ids against nmmo at start-up.
"""

from dataclasses import dataclass

# nmmo.lib.material indices
VOID, WATER, GRASS, SCRUB, FOLIAGE, STONE, SLAG, ORE = 0, 1, 2, 3, 4, 5, 6, 7
STUMP, TREE, FRAGMENT, CRYSTAL, WEEDS, HERB, OCEAN, FISH = 8, 9, 10, 11, 12, 13, 14, 15
IMPASSABLE = frozenset({VOID, WATER, STONE, OCEAN, FISH})

# llm_harness.perception.DIRECTIONS order, which is the order of nmmo's Direction edges
DIRECTIONS = ("north", "south", "east", "west", "stay")
STEPS = {"north": (-1, 0), "south": (1, 0), "east": (0, 1), "west": (0, -1), "stay": (0, 0)}

VISION = 7  # PLAYER_VISION_RADIUS: the 15x15 observation window
ATTACK_REACH = 3  # COMBAT_{MELEE,RANGE,MAGE}_REACH, Chebyshev distance
GIVE_RANGE = VISION  # Give and GiveGold work on anyone in view
RESOURCE_BASE = 100  # full food and water
FOOD_LOSS = 5  # RESOURCE_DEPLETION_RATE: food and water lost per tick
STARVE_DAMAGE = 10  # RESOURCE_STARVATION_RATE and RESOURCE_DEHYDRATION_RATE, per tick at 0
REGEN_PER_TICK = 10  # 10% of max health per tick while food and water are above half
SPAWN_IMMUNITY = 20  # COMBAT_SPAWN_IMMUNITY ticks


def consumable_restore(level: int) -> int:
	"""PROFESSION_CONSUMABLE_RESTORE: food+water for a ration, health for a potion."""
	return 50 + 5 * level


@dataclass(frozen=True)
class Resource:
	"""A harvestable tile kind. ``adjacent`` resources are used from a neighbouring tile."""

	kind: str
	material: int
	adjacent: bool
	yields: str  # "food", "water" or an item name
	tool: str  # item that raises the yield level, "" if none
	skill: str  # profession skill that gains experience, "" if none
	label: str  # how the prompts name the place
	extra: str = ""  # a rarer drop, for the option description


RESOURCES = {
	"food": Resource("food", FOLIAGE, False, "food", "", "", "bushes"),
	"water": Resource("water", WATER, True, "water", "", "", "water"),
	"fish": Resource("fish", FISH, True, "ration", "rod", "fishing", "fishing spot"),
	"herb": Resource("herb", HERB, False, "potion", "gloves", "herbalism", "herbs"),
	"ore": Resource("ore", ORE, False, "whetstone", "pickaxe", "prospecting", "ore", "wand"),
	"tree": Resource("tree", TREE, False, "arrow", "axe", "carving", "tree", "spear"),
	"crystal": Resource("crystal", CRYSTAL, False, "runes", "chisel", "alchemy", "crystal", "bow"),
}
RESOURCE_BY_MATERIAL = {r.material: r for r in RESOURCES.values()}
# item name -> the resource kind that yields it (for goal lines)
YIELD_SOURCE = {r.yields: r.kind for r in RESOURCES.values() if r.skill}

# nmmo.systems.item.ITEM_TYPE_ID -> name (same table as llm_harness.perception.ITEM_NAMES)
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
ARMOR = frozenset({"hat", "top", "bottom"})
WEAPONS = {"spear": "melee", "bow": "range", "wand": "mage"}
TOOLS = frozenset({"rod", "gloves", "pickaxe", "axe", "chisel"})
AMMO = {"whetstone": "melee", "arrow": "range", "runes": "mage"}
CONSUMABLES = frozenset({"ration", "potion"})
TOOL_FOR = {r.tool: r.kind for r in RESOURCES.values() if r.tool}

NPC_TYPES = {1: "passive", 2: "neutral", 3: "hostile"}
STYLE_NAMES = {"melee": "melee", "range": "ranged", "mage": "magic"}


def equip_slot(name: str) -> str:
	"""Which equipment slot an item goes to, or "" when it cannot be equipped."""
	if name in ARMOR:
		return name
	if name in WEAPONS or name in TOOLS:
		return "held"
	if name in AMMO:
		return "ammunition"
	return ""


def passable(material: int) -> bool:
	return material not in IMPASSABLE
