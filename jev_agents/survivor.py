"""A Jev-controlled survivor: one Neural MMO 2.1 player plus Jevler2's Character layer.

Pure: it reads a ``View`` and the terrain grid and returns ``env.step`` action dicts, so
it is tested without nmmo.

- ``valid_options(menu)`` lists high-level choices in Jevler2's ``{id, type, target,
  desc, dist}`` shape (plus ``args``). Ids are stable while the choice exists, so an
  answer can be checked against the options at apply time.
- ``apply_option`` starts one; ``next_action`` turns the running option into one legal
  action per tick (path finding, attack reach, item slots), checked against the masks.
- ``observe`` reads each new ``View`` and records events: hits, meals, harvests, kills,
  level-ups and death.
"""

from collections import deque

from jev_agents import prompts
from jev_agents import rules as R
from jev_agents.geometry import (
	bfs,
	chebyshev,
	compass,
	direction,
	neighbours,
	pos_text,
	ring,
	tiles,
	walkable,
)
from jev_agents.view import Being, Thing, View

ATTACK_WINDOW = 5  # ticks a hit keeps the survivor "under attack"
RECENT_MAX = 6
MEMORY_TICKS = 400  # forget resources not seen for this long
UNREACHABLE_TICKS = 30  # skip a place this long after no path to it was found
SELL_PRICES = (5, 10, 20)
GIFT_GOLD = 5
EXPLORE = {
	"n": ("north", (-1, 0)),
	"s": ("south", (1, 0)),
	"e": ("east", (0, 1)),
	"w": ("west", (0, -1)),
}
DEADLINES = {
	"rest": 12,
	"flee": 6,
	"explore": 30,
	"go_to": 40,
	"attack": 30,
	"protect": 40,
	"help": 50,
	"forage": 40,
	"drink": 40,
	"harvest": 40,
	"give": 30,
	"give_gold": 30,
}
HARVEST_VERBS = {
	"fish": "fish at the fishing spot",
	"herb": "gather herbs",
	"ore": "mine ore",
	"tree": "chop the tree",
	"crystal": "cut crystal",
}
NEED_TEXT = {"fight": "fighting off a creature", "food": "with food"}


def item_label(thing: Thing) -> str:
	return f"{thing.name} lvl {thing.level}"


class Survivor:
	def __init__(self, board, sid: str, name: str, personality_label: str, personality: str):
		self.board = board
		self.id = sid
		self.display_name = name
		self.personality_label = personality_label
		self.personality = personality
		self.ent_id = 0
		self.view: View | None = None
		self.prev: View | None = None
		self.alive = True
		self.action: dict = {}
		self.submenu = ""
		self.help_inbox: list[dict] = []
		self.my_request: dict | None = None
		self.recent: deque = deque(maxlen=RECENT_MAX)
		self.memory: dict = {}  # (r, c) -> {"mat": material, "seen": tick}
		self.unreachable: dict = {}  # (r, c) or ("person", id) -> tick a path failed
		self.last_hit: dict = {}
		self.prev_choice: dict = {}
		self.last_fit: dict = {}
		self.last_decision: dict = {}
		self.danger = 0.0
		self.starving = False
		self.stats = {
			"deaths": 0,
			"kills": 0,
			"harvests": 0,
			"meals": 0,
			"gifts": 0,
			"decisions": 0,
			"errors": 0,
			"invalid": 0,
			"hits_taken": 0,
			"damage_taken": 0,
		}

	# ------------------------------------------------------------------ basics
	@property
	def me(self):
		return self.view.me

	@property
	def pos(self) -> tuple[int, int]:
		return self.view.me.pos

	@property
	def hp(self) -> int:
		return self.view.me.hp if self.view else 0

	@property
	def tick(self) -> int:
		return self.board.tick

	@property
	def terrain(self):
		return self.board.terrain

	def teammates(self) -> list:
		return [o for o in self.board.survivors if o is not self and o.alive and o.view]

	def team_ids(self) -> set:
		return {o.ent_id for o in self.board.survivors}

	def under_attack(self) -> bool:
		return (
			self.alive
			and bool(self.last_hit)
			and self.tick - self.last_hit["tick"] <= ATTACK_WINDOW
		)

	def is_idle(self) -> bool:
		return not self.action

	def current_menu(self) -> str:
		if self.help_inbox and self.action.get("type") != "help":
			return "help"
		return self.submenu or "action"

	def status_line(self) -> str:
		return self.action.get("desc", "nothing") if self.action else "nothing"

	def log_event(self, text: str) -> None:
		self.recent.append(f"[{self.tick}] {text}")
		self.board.log_event(self, text)

	def being(self, ent_id: int) -> Being | None:
		for b in self.view.beings:
			if b.id == ent_id:
				return b
		return None

	def npcs(self) -> list[Being]:
		return [b for b in self.view.beings if b.kind == "npc" and b.hp > 0]

	def hostile(self, b: Being) -> bool:
		"""Will fight a survivor: a hostile creature, or any creature already fighting one."""
		return b.kind == "npc" and (b.npc_type == 3 or b.target_id in self.team_ids())

	def threats_near(self, pos, radius: int) -> list[Being]:
		return [b for b in self.npcs() if self.hostile(b) and chebyshev(pos, b.pos) <= radius]

	def things(self, *, usable: bool = True) -> list[Thing]:
		"""Inventory items, one per (name, level), skipping listed ones."""
		seen, out = set(), []
		for t in self.view.inventory:
			key = (t.name, t.level, t.equipped)
			if key in seen or (usable and t.listed):
				continue
			seen.add(key)
			out.append(t)
		return out

	def count(self, name: str) -> int:
		return sum(t.quantity for t in self.view.inventory if t.name == name and not t.listed)

	def find_slot(self, name: str, level: int, *, equipped: bool | None = False) -> int:
		for t in self.view.inventory:
			same = t.name == name and t.level == level and not t.listed
			if same and (equipped is None or t.equipped == equipped):
				return t.slot
		return -1

	def _opt(self, oid, kind, target, values, dist=0, template="", **args) -> dict:
		desc = prompts.action_desc(template or kind, values)
		return {"id": oid, "type": kind, "target": target, "desc": desc, "dist": dist, "args": args}

	# ------------------------------------------------------------------ memory
	def remember(self) -> None:
		"""Record the resource tiles in view; forget ones that changed or went stale."""
		r0, c0 = self.pos
		for r in range(r0 - R.VISION, r0 + R.VISION + 1):
			for c in range(c0 - R.VISION, c0 + R.VISION + 1):
				if not (0 <= r < len(self.terrain) and 0 <= c < len(self.terrain[0])):
					continue
				mat = int(self.terrain[r][c])
				if mat in R.RESOURCE_BY_MATERIAL:
					self.memory[(r, c)] = {"mat": mat, "seen": self.tick}
				else:
					self.memory.pop((r, c), None)
		stale = [p for p, m in self.memory.items() if self.tick - m["seen"] > MEMORY_TICKS]
		for p in stale:
			del self.memory[p]

	def known(self, kind: str) -> list[tuple[int, tuple[int, int], dict]]:
		"""Remembered tiles of one resource kind, nearest first, skipping unreachable ones."""
		mat = R.RESOURCES[kind].material
		out = []
		adjacent = R.RESOURCES[kind].adjacent
		gone = []
		for p, m in self.memory.items():
			if m["mat"] != mat or self.tick - self.unreachable.get(p, -1000) < UNREACHABLE_TICKS:
				continue
			if int(self.terrain[p[0]][p[1]]) != mat:
				gone.append(p)  # a teammate has seen it used up since
				continue
			if adjacent and not any(walkable(self.terrain, n) for n in neighbours(p)):
				continue  # e.g. a fishing spot out in open water: nobody can stand next to it
			out.append((tiles(self.pos, p), p, m))
		for p in gone:
			del self.memory[p]
		out.sort(key=lambda x: (x[0], x[1]))
		return out

	# ------------------------------------------------------------------ option building
	def valid_options(self, menu: str = "action") -> list[dict]:
		if not self.alive or self.view is None:
			return []
		if menu == "help":
			return self._help_options()
		if menu == "trade":
			return self._trade_options()
		opts = self._attack_options()
		opts += self._protect_options()
		opts += self._survival_options()
		opts += self._harvest_options()
		opts += self._item_options()
		opts += self._gift_options()
		opts += self._people_options()
		opts += self._misc_options()
		return opts

	def fight_preview(self, b: Being) -> dict:
		out, inc = max(b.dmg_out, 0), max(b.dmg_in, 0)
		hits = -(-b.hp // out) if out > 0 else 999
		loss = inc * hits if b.npc_type != 1 else 0
		return {"out": out, "in": inc, "hits": hits, "loss": loss, "lvl": b.level}

	def _attack_options(self) -> list[dict]:
		opts = []
		plain = not self.board.cfg.get("attack_preview", True)
		for b in self.npcs()[:3]:
			out_of_reach = chebyshev(self.pos, b.pos) > R.ATTACK_REACH
			failed = self.tick - self.unreachable.get(("npc", b.id), -1000) < UNREACHABLE_TICKS
			if out_of_reach and failed:
				continue  # no path to it a moment ago (across water, behind stone)
			f = self.fight_preview(b)
			note = ""
			if f["out"] <= 0:
				note = " - you cannot hurt it"
			elif f["loss"] >= self.hp:
				note = " - likely fatal"
			if b.npc_type == 1:
				note += " (it never fights back)"
			values = {
				"npc": R.NPC_TYPES.get(b.npc_type, "creature"),
				"lvl": b.level,
				"hp": b.hp,
				"style": R.STYLE_NAMES.get(b.style, b.style),
				"dist": tiles(self.pos, b.pos),
				"dir": compass(self.pos, b.pos),
				"dmg_out": f["out"],
				"dmg_in": f["in"] if b.npc_type != 1 else 0,
				"hits": f["hits"] if f["out"] > 0 else "no",
				"loss": f["loss"] if f["out"] > 0 else "?",
				"note": note,
			}
			opts.append(
				self._opt(
					f"attack_n{b.id}",
					"attack",
					R.NPC_TYPES.get(b.npc_type, "creature"),
					values,
					values["dist"],
					template="attack_plain" if plain else "",
					ent=b.id,
					lvl=b.level,
					npc_type=b.npc_type,
					preview=f,
				)
			)
		return opts

	def _protect_options(self) -> list[dict]:
		opts = []
		for other in self.teammates():
			d = tiles(self.pos, other.pos)
			if d > 30:
				continue
			threats = other.threats_near(other.pos, 4)
			if not threats:
				continue
			values = {
				"target_name": other.display_name,
				"state_note": " (under attack)" if other.under_attack() else "",
				"threats": len(threats),
				"dist": d,
				"dir": compass(self.pos, other.pos),
			}
			opts.append(
				self._opt(
					f"protect_{other.id}",
					"protect",
					other.id,
					values,
					d,
					person=other.id,
					person_name=other.display_name,
				)
			)
		return opts

	def _place_values(self, p, note: str = "") -> dict:
		return {"dist": tiles(self.pos, p), "dir": compass(self.pos, p), "note": note}

	def _survival_options(self) -> list[dict]:
		opts = []
		me = self.me
		food = self.known("food")
		if food and me.food < 90:
			d, p, _m = food[0]
			values = self._place_values(p, f" (food now {me.food})")
			opts.append(self._opt("forage_food", "forage", "food", values, d, pos=p))
		water = self.known("water")
		if water and me.water < 90:
			d, p, _m = water[0]
			values = self._place_values(p, f" (water now {me.water})")
			opts.append(self._opt("drink_water", "drink", "water", values, d, pos=p))
		return opts

	def _harvest_options(self) -> list[dict]:
		if not self.view.inventory_space:
			return []
		opts = []
		for kind, verb in HARVEST_VERBS.items():
			found = self.known(kind)
			if not found:
				continue
			d, p, _m = found[0]
			res = R.RESOURCES[kind]
			yields = f"a {res.yields}" if res.yields != "runes" else "runes"
			if res.extra:
				yields += f" (sometimes a {res.extra})"
			note = ""
			if res.tool and self.me.held == res.tool:
				note = f" (your {res.tool} gives lvl {self.me.held_level + 1} items)"
			elif res.tool:
				note = f" (no {res.tool} held: lvl 1 items)"
			values = dict(self._place_values(p, note), verb=verb, yields=yields)
			opts.append(self._opt(f"harvest_{kind}", "harvest", kind, values, d, pos=p))
		return opts

	def _usable_slots(self) -> set[int]:
		"""Slots the game lets the survivor use this tick (level requirements, combat)."""
		return {o.args["InventoryItem"] for o in self.view.legal if o.head == "Use"}

	def _item_options(self) -> list[dict]:
		opts = []
		me = self.me
		usable = self._usable_slots()
		for t in self.things():
			if not any(
				x.slot in usable
				for x in self.view.inventory
				if (x.name, x.level) == (t.name, t.level)
			):
				continue  # e.g. gear above the survivor's skill level: offering it loops forever
			if t.name == "ration" and (me.food < 90 or me.water < 90):
				values = {
					"item": t.name,
					"gain": R.consumable_restore(t.level),
					"amount": self.count(t.name),
				}
				opts.append(
					self._opt(
						f"eat_ration_{t.level}", "eat", "ration", values, item=t.name, level=t.level
					)
				)
			elif t.name == "potion" and me.hp < 100:
				gain = min(R.consumable_restore(t.level), 100 - me.hp)
				values = {"item": t.name, "gain": gain, "amount": self.count(t.name)}
				opts.append(
					self._opt(
						f"heal_potion_{t.level}",
						"heal",
						"potion",
						values,
						item=t.name,
						level=t.level,
					)
				)
			elif self._worth_equipping(t):
				values = {"item": item_label(t), "effect": self._equip_effect(t)}
				opts.append(
					self._opt(
						f"equip_{t.name}_{t.level}",
						"equip",
						t.name,
						values,
						item=t.name,
						level=t.level,
						replaces=self._replaces(t),
					)
				)
		return opts

	def _replaces(self, t: Thing) -> str:
		me = self.me
		slot = R.equip_slot(t.name)
		if slot == "held":
			return me.held
		if slot == "ammunition":
			return me.ammo
		return slot if slot in me.armor else ""

	def _worth_equipping(self, t: Thing) -> bool:
		"""Unequipped gear the survivor can use. Ammunition only when the slot is empty or it
		fits the held weapon better than the current ammunition, so two stacks are never
		swapped back and forth."""
		me = self.me
		if t.equipped or me.in_combat or not R.equip_slot(t.name):
			return False
		if t.name in R.AMMO and me.ammo:
			style = R.WEAPONS.get(me.held, "")
			return R.AMMO[t.name] == style and R.AMMO.get(me.ammo) != style
		return True

	def _equip_effect(self, t: Thing) -> str:
		me = self.me
		slot = R.equip_slot(t.name)
		if t.name in R.TOOLS:
			effect = f" (better {R.RESOURCES[R.TOOL_FOR[t.name]].label} yields)"
		elif t.name in R.WEAPONS:
			effect = f" ({R.STYLE_NAMES[R.WEAPONS[t.name]]} weapon, more attack)"
		elif t.name in R.AMMO:
			effect = f" ({R.STYLE_NAMES[R.AMMO[t.name]]} ammunition, more attack)"
		else:
			effect = " (more defense)"
		current = me.held if slot == "held" else (me.ammo if slot == "ammunition" else "")
		if slot in R.ARMOR and slot in me.armor:
			current = slot
		return effect + (f", replaces your {current}" if current else "")

	def _gift_reason(self, other, t: Thing) -> str:
		ome = other.me
		if t.name == "ration":
			return f" (their food {ome.food}, water {ome.water})"
		if t.name == "potion":
			return f" (their HP {ome.hp})"
		return ""

	def _gift_options(self) -> list[dict]:
		me = self.me
		if me.in_combat:
			return []
		gifts = [t for t in self.things() if not t.equipped and t.name in R.ITEM_NAMES.values()]
		opts = []
		for other in self.teammates():
			d = tiles(self.pos, other.pos)
			if d > 20:
				continue
			for t in gifts[:3]:
				values = {
					"target_name": other.display_name,
					"item": "a " + item_label(t) if t.name != "runes" else item_label(t),
					"reason": self._gift_reason(other, t),
					"dist": d,
					"dir": compass(self.pos, other.pos),
				}
				opts.append(
					self._opt(
						f"give_{t.name}_{t.level}_{other.id}",
						"give",
						t.name,
						values,
						d,
						item=t.name,
						level=t.level,
						person=other.id,
						person_name=other.display_name,
					)
				)
			if me.gold >= GIFT_GOLD:
				values = {
					"target_name": other.display_name,
					"amount": GIFT_GOLD,
					"gold": me.gold,
					"dist": d,
					"dir": compass(self.pos, other.pos),
				}
				opts.append(
					self._opt(
						f"give_gold_{other.id}",
						"give_gold",
						other.id,
						values,
						d,
						amount=GIFT_GOLD,
						person=other.id,
						person_name=other.display_name,
					)
				)
		return opts[:6]

	def _people_options(self) -> list[dict]:
		opts = []
		for other in self.teammates():
			if self.tick - self.unreachable.get(("person", other.id), -1000) < UNREACHABLE_TICKS:
				continue
			d = tiles(self.pos, other.pos)
			if d > 3:
				values = {
					"target_name": other.display_name,
					"dist": d,
					"dir": compass(self.pos, other.pos),
				}
				opts.append(
					self._opt(
						f"go_to_{other.id}",
						"go_to",
						other.id,
						values,
						d,
						person=other.id,
						person_name=other.display_name,
					)
				)
		return opts

	def help_need(self) -> str:
		"""What this survivor could ask for now: "fight", "food" or ""."""
		if self.my_request is not None or not self.teammates():
			return ""
		if self.threats_near(self.pos, 4) or self.under_attack():
			return "fight"
		if self.me.food < 30 and not self.count("ration") and not self.known("food"):
			return "food"
		return ""

	def _misc_options(self) -> list[dict]:
		opts = []
		need = self.help_need()
		if need:
			opts.append(
				self._opt(
					f"request_help_{need}",
					"request_help",
					need,
					{"need": NEED_TEXT[need]},
					need=need,
				)
			)
		if not self.me.in_combat and (self._sellable() or self.view.market):
			opts.append(self._opt("trade_menu", "trade_menu", "", {}))
		if any(self.hostile(b) and chebyshev(self.pos, b.pos) <= 6 for b in self.npcs()):
			opts.append(self._opt("flee", "flee", "", {}))
		for key, (name, _delta) in EXPLORE.items():
			if self._explore_goal(key) is not None:
				opts.append(self._opt(f"explore_{key}", "explore", key, {"dir_name": name}))
		if self.me.hp < 100:
			opts.append(self._opt("rest", "rest", "", {}))
		return opts

	def _sellable(self) -> list[Thing]:
		return [t for t in self.things() if not t.equipped]

	def _trade_options(self) -> list[dict]:
		opts = []
		if not self.me.in_combat:
			if self.view.inventory_space:
				for o in self.view.market[:6]:
					values = {"item": f"{o.name} lvl {o.level}", "price": o.price}
					opts.append(
						self._opt(
							f"buy_{o.name}_{o.level}_p{o.price}",
							"buy",
							o.name,
							values,
							item=o.name,
							level=o.level,
							price=o.price,
						)
					)
			for t in self._sellable()[:4]:
				for price in SELL_PRICES:
					values = {"item": item_label(t), "price": price}
					opts.append(
						self._opt(
							f"sell_{t.name}_{t.level}_p{price}",
							"sell",
							t.name,
							values,
							item=t.name,
							level=t.level,
							price=price,
						)
					)
		opts.append(self._opt("cancel", "cancel", "", {}))
		return opts

	def _help_options(self) -> list[dict]:
		req = self.help_inbox[0]
		who = self.board.by_id(req["from"])
		d = tiles(self.pos, who.pos)
		values = {
			"requester": who.display_name,
			"need": NEED_TEXT[req["need"]],
			"dist": d,
			"dir": compass(self.pos, who.pos),
		}
		args = {"person": who.id, "person_name": who.display_name}
		return [
			self._opt(f"help_{who.id}", "help", who.id, values, d, need=req["need"], **args),
			self._opt("decline_help", "decline_help", who.id, {}, 0, **args),
		]

	# ------------------------------------------------------------------ applying a choice
	def apply_option(self, opt: dict) -> None:
		kind = opt["type"]
		if kind in ("trade_menu", "cancel", "request_help", "decline_help"):
			self._apply_instant(opt)
			return
		self.submenu = ""
		a = dict(opt, started=self.tick, path=[], args=dict(opt.get("args", {})))
		if kind == "help":
			req = self.help_inbox.pop(0) if self.help_inbox else {}
			a["args"]["request"] = req
			self.log_event(f"agreed to help {opt['args']['person_name']}")
		if kind == "explore":
			goal = self._explore_goal(opt["target"])
			if goal is None:
				self.log_event(f"could not explore {EXPLORE[opt['target']][0]}: blocked")
				self.action = {}
				return
			a["goal"] = goal
		me = self.me
		a["before"] = {"food": me.food, "water": me.water, "hp": me.hp, "gold": me.gold}
		a["inv_before"] = self._inv_counts()
		a["deadline"] = self.tick + DEADLINES.get(kind, 30)
		self.action = a

	def _apply_instant(self, opt: dict) -> None:
		kind = opt["type"]
		self.action = {}
		if kind == "trade_menu":
			self.submenu = "trade"
		elif kind == "cancel":
			self.submenu = ""
		elif kind == "request_help":
			self.board.post_help(self, opt["args"]["need"])
		elif kind == "decline_help":
			req = self.help_inbox.pop(0) if self.help_inbox else None
			if req:
				self.log_event(f"declined {self.board.by_id(req['from']).display_name}'s request")

	def _inv_counts(self) -> dict:
		out: dict = {}
		for t in self.view.inventory:
			out[(t.name, t.level)] = out.get((t.name, t.level), 0) + t.quantity
		return out

	def _explore_goal(self, key: str):
		"""A reachable tile 6-14 steps away in that direction (cached for this tick and spot)."""
		stamp = (self.tick, self.pos)
		if getattr(self, "_explore_stamp", None) != stamp:
			self._explore_stamp = stamp
			self._explore_cache = {}
		if key not in self._explore_cache:
			self._explore_cache[key] = self._find_explore_goal(key)
		return self._explore_cache[key]

	def _find_explore_goal(self, key: str):
		dr, dc = EXPLORE[key][1]
		r, c = self.pos
		for k in range(14, 5, -2):
			center = (r + dr * k, c + dc * k)
			goals = {p for p in ring(center, 2) if walkable(self.terrain, p)}
			if not goals:
				continue
			path = bfs(self.terrain, self.pos, goals, self._blocked(), max_nodes=2500)
			if path:
				return path[-1]
		return None

	# ------------------------------------------------------------------ per-tick execution
	def _finish(self, outcome: str = "") -> None:
		if outcome:
			self.log_event(outcome)
		self.action = {}

	def _blocked(self) -> set:
		return {b.pos for b in self.view.beings}

	def _move(self, name: str) -> dict:
		return {"Move": {"Direction": R.DIRECTIONS.index(name)}}

	def _walk(self, goals, label: str, key=None) -> dict | None:
		"""One step along a path to any goal tile; ``None`` when already there.

		Marks ``key`` unreachable and finishes the action when there is no path.
		"""
		goals = {g for g in goals if walkable(self.terrain, g) or g in self._blocked()}
		if self.pos in goals:
			return None
		a = self.action
		path = a.get("path") or []
		blocked = self._blocked()
		if (
			not path
			or path[-1] not in goals
			or path[0] in blocked
			or chebyshev(self.pos, path[0]) != 1
		):
			path = bfs(self.terrain, self.pos, goals, blocked)
		if path is None or not path:
			self.unreachable[key if key is not None else label] = self.tick
			self._finish(f"could not reach {label}")
			return {}
		a["path"] = path
		step = path[0]
		name = direction(self.pos, step)
		if f"move:{name}" not in self.view.legal_ids():
			a["path"] = []
			return {}
		a["path"] = path[1:]
		return self._move(name)

	def next_action(self) -> dict:
		"""The ``env.step`` entry for this tick; ``{}`` means stay put."""
		if not self.alive or self.view is None or not self.action:
			return {}
		a = self.action
		if self.tick >= a["deadline"]:
			self._finish(f"gave up on: {a['desc']}")
			return {}
		handler = getattr(self, "_do_" + a["type"], None)
		if handler is None:
			self._finish()
			return {}
		return handler(a) or {}

	def _style_for(self, b: Being) -> str:
		held = R.WEAPONS.get(self.me.held, "melee")
		legal = self.view.legal_ids()
		for style in (held, "melee", "range", "mage"):
			if f"attack:{b.index}:{style}" in legal:
				return style
		return ""

	def _strike(self, b: Being) -> dict:
		"""Attack when in reach, else close in."""
		if chebyshev(self.pos, b.pos) <= R.ATTACK_REACH:
			style = self._style_for(b)
			if style:
				return {
					"Attack": {"Style": ("melee", "range", "mage").index(style), "Target": b.index}
				}
		goals = {p for p in ring(b.pos, 2) if walkable(self.terrain, p)}
		self.action["path"] = []
		return self._walk(goals, "the creature", key=("npc", b.id)) or {}

	def _do_attack(self, a) -> dict:
		b = self.being(a["args"]["ent"])
		if b is None or b.hp <= 0:
			gold = self.me.gold - a["before"]["gold"]
			won = gold > 0 or self._inv_counts() != a["inv_before"]
			if won:
				self.stats["kills"] += 1
			self._finish(
				f"defeated the {a['target']}" if won else f"lost sight of the {a['target']}"
			)
			return {}
		return self._strike(b)

	def _defend(self, a, other) -> dict:
		threats = other.threats_near(other.pos, 4) if other.alive else []
		mine = [b for b in threats if self.being(b.id)]
		if not other.alive:
			self._finish(f"{other.display_name} is gone")
			return {}
		if not threats:
			a["calm"] = a.get("calm", 0) + 1
			if a["calm"] >= 3:
				self._finish(f"{other.display_name} is safe")
				return {}
		if mine:
			target = min(mine, key=lambda b: chebyshev(other.pos, b.pos))
			return self._strike(target)
		goals = {p for p in ring(other.pos, 2) if walkable(self.terrain, p)}
		return self._walk(goals, other.display_name, key=("person", other.id)) or {}

	def _do_protect(self, a) -> dict:
		return self._defend(a, self.board.by_id(a["args"]["person"]))

	def _do_help(self, a) -> dict:
		other = self.board.by_id(a["args"]["person"])
		if a["args"].get("need") == "food":
			for name in ("ration", "potion"):
				for t in self.things():
					if t.name == name and not t.equipped:
						a["args"].update(item=t.name, level=t.level)
						return self._do_give(a)
			self._finish(f"had no food left for {other.display_name}")
			return {}
		return self._defend(a, other)

	def _place_goals(self, a) -> set:
		p = tuple(a["args"]["pos"])
		kind = a["target"]
		if R.RESOURCES[kind].adjacent:
			return {n for n in neighbours(p) if walkable(self.terrain, n)}
		return {p}

	def _do_forage(self, a) -> dict:
		if self.me.food > a["before"]["food"] + 10 or self.me.food >= 95:
			self.stats["meals"] += 1
			self._finish("ate at the bushes")
			return {}
		return self._go_to_place(a)

	def _do_drink(self, a) -> dict:
		if self.me.water >= 95:
			self._finish("drank water")
			return {}
		return self._go_to_place(a)

	def _go_to_place(self, a) -> dict:
		p = tuple(a["args"]["pos"])
		mat = int(self.terrain[p[0]][p[1]])
		if mat != R.RESOURCES[a["target"]].material:
			self._finish(f"nothing left at the {R.RESOURCES[a['target']].label}")
			return {}
		step = self._walk(self._place_goals(a), f"the {R.RESOURCES[a['target']].label}", key=p)
		if not self.action and self.unreachable.get(p) == self.tick:
			self._skip_patch(p, mat)
		if step is None:
			a["waited"] = a.get("waited", 0) + 1
			if a["waited"] > 3:
				self._finish()
			return {}
		return step

	def _skip_patch(self, p, mat: int) -> None:
		"""No path to ``p``: tiles of the same kind right around it are almost always cut off
		too (an ore vein behind stone, a lake's fishing spots), so skip them for a while."""
		for q, m in self.memory.items():
			if m["mat"] == mat and chebyshev(p, q) <= 3:
				self.unreachable[q] = self.tick

	def _do_harvest(self, a) -> dict:
		gained = {
			k: v - a["inv_before"].get(k, 0)
			for k, v in self._inv_counts().items()
			if v > a["inv_before"].get(k, 0)
		}
		if gained:
			self.stats["harvests"] += 1
			got = ", ".join(f"{name} lvl {lvl}" for name, lvl in gained)
			self._finish(f"harvested {got}")
			return {}
		if not self.view.inventory_space:
			self._finish("inventory full")
			return {}
		return self._go_to_place(a)

	def _use(self, a, verb: str) -> dict:
		usable = self._usable_slots()
		slot = next(
			(
				x.slot
				for x in self.view.inventory
				if (x.name, x.level) == (a["args"]["item"], a["args"]["level"]) and x.slot in usable
			),
			self.find_slot(a["args"]["item"], a["args"]["level"]),
		)
		self._finish()
		if slot < 0 or f"use:{slot}" not in self.view.legal_ids():
			self.log_event(f"could not {verb} the {a['args']['item']}")
			return {}
		if verb == "eat":
			self.stats["meals"] += 1
		return {"Use": {"InventoryItem": slot}}

	def _do_eat(self, a) -> dict:
		return self._use(a, "eat")

	def _do_heal(self, a) -> dict:
		return self._use(a, "drink")

	def _do_equip(self, a) -> dict:
		return self._use(a, "equip")

	def _do_give(self, a) -> dict:
		other = self.board.by_id(a["args"]["person"])
		if not other.alive:
			self._finish(f"{other.display_name} is gone")
			return {}
		b = self.being(other.ent_id)
		slot = self.find_slot(a["args"]["item"], a["args"]["level"])
		if slot < 0:
			self._finish(f"no {a['args']['item']} left to give")
			return {}
		if b is not None and f"give:{slot}:{b.index}" in self.view.legal_ids():
			self.stats["gifts"] += 1
			self._finish(f"gave {other.display_name} a {a['args']['item']}")
			return {"Give": {"InventoryItem": slot, "Target": b.index}}
		goals = {p for p in ring(other.pos, 2) if walkable(self.terrain, p)}
		return self._walk(goals, other.display_name, key=("person", other.id)) or {}

	def _do_give_gold(self, a) -> dict:
		other = self.board.by_id(a["args"]["person"])
		b = self.being(other.ent_id) if other.alive else None
		amount = a["args"]["amount"]
		if b is not None and f"give_gold:{b.index}:{amount}" in self.view.legal_ids():
			self.stats["gifts"] += 1
			self._finish(f"gave {other.display_name} {amount} gold")
			return {"GiveGold": {"Price": amount - 1, "Target": b.index}}
		if not other.alive or self.me.gold < amount:
			self._finish()
			return {}
		goals = {p for p in ring(other.pos, 2) if walkable(self.terrain, p)}
		return self._walk(goals, other.display_name, key=("person", other.id)) or {}

	def _do_sell(self, a) -> dict:
		slot = self.find_slot(a["args"]["item"], a["args"]["level"])
		price = a["args"]["price"]
		self._finish()
		if slot < 0 or f"sell:{slot}:{price}" not in self.view.legal_ids():
			self.log_event(f"could not list the {a['args']['item']}")
			return {}
		self.log_event(f"listed {a['args']['item']} for {price} gold")
		return {"Sell": {"InventoryItem": slot, "Price": price - 1}}

	def _do_buy(self, a) -> dict:
		self._finish()
		want = (a["args"]["item"], a["args"]["level"], a["args"]["price"])
		legal = self.view.legal_ids()
		for o in self.view.market:
			if (o.name, o.level, o.price) == want and f"buy:{o.index}" in legal:
				self.log_event(f"bought {o.name} for {o.price} gold")
				return {"Buy": {"MarketItem": o.index}}
		self.log_event(f"could not buy the {a['args']['item']}")
		return {}

	def _do_go_to(self, a) -> dict:
		other = self.board.by_id(a["args"]["person"])
		if not other.alive:
			self._finish(f"{other.display_name} is gone")
			return {}
		if chebyshev(self.pos, other.pos) <= 2:
			self._finish(f"reached {other.display_name}")
			return {}
		goals = {p for p in ring(other.pos, 2) if walkable(self.terrain, p)}
		return self._walk(goals, other.display_name, key=("person", other.id)) or {}

	def _do_explore(self, a) -> dict:
		step = self._walk({tuple(a["goal"])}, f"the {EXPLORE[a['target']][0]}")
		if step is None:
			self._finish()
			return {}
		return step

	def _do_flee(self, a) -> dict:
		threats = [b for b in self.npcs() if self.hostile(b) and chebyshev(self.pos, b.pos) <= 6]
		if not threats:
			self._finish("got away")
			return {}
		best, best_score = None, sum(chebyshev(self.pos, b.pos) for b in threats)
		for name, (dr, dc) in R.STEPS.items():
			if name == "stay" or f"move:{name}" not in self.view.legal_ids():
				continue
			p = (self.pos[0] + dr, self.pos[1] + dc)
			score = sum(chebyshev(p, b.pos) for b in threats)
			if score > best_score:
				best, best_score = name, score
		return self._move(best) if best else {}

	def _do_rest(self, a) -> dict:
		if self.me.hp >= 100:
			self._finish("rested to full health")
		elif self.threats_near(self.pos, 5):
			self._finish("stopped resting: a creature is close")
		return {}

	# ------------------------------------------------------------------ observing
	def observe(self, view: View) -> None:
		"""Take this tick's view and record what changed since the last one."""
		self.prev, self.view = self.view, view
		if not view.me.alive:
			if self.alive:
				self.alive = False
				self.stats["deaths"] += 1
				self.action = {}
				self.help_inbox = []
				self.log_event("died")
				self.board.cancel_help(self)
			return
		self.remember()
		if self.prev is None:
			return
		self._observe_body(self.prev.me, view.me)
		self._observe_items()

	def _observe_body(self, old, new) -> None:
		lost = old.hp - new.hp
		if lost > 0 and (new.in_combat or new.attacker_id):
			attacker = self.being(new.attacker_id)
			by = (
				f"a {R.NPC_TYPES.get(attacker.npc_type, 'creature')} lvl {attacker.level}"
				if attacker
				else "a creature"
			)
			self.last_hit = {"tick": self.tick, "by": by, "amount": lost}
			self.stats["hits_taken"] += 1
			self.stats["damage_taken"] += lost
			self.log_event(f"hit by {by} for {lost}")
			self.board.on_attacked(self)
		starving = new.food == 0 or new.water == 0
		if starving and not self.starving:
			self.log_event(
				"starving: " + ("no food" if new.food == 0 else "no water") + ", losing HP"
			)
		self.starving = starving
		for skill, lvl in new.levels.items():
			if lvl > old.levels.get(skill, lvl):
				self.log_event(f"{skill} level {lvl}")
		if new.gold > old.gold:
			self.log_event(f"+{new.gold - old.gold} gold")

	def _observe_items(self) -> None:
		if self.action.get("type") == "harvest":
			return  # the harvest itself reports what it got
		before: dict = {}
		for t in self.prev.inventory:
			before[(t.name, t.level)] = before.get((t.name, t.level), 0) + t.quantity
		after = self._inv_counts()
		for (name, lvl), n in after.items():
			if n > before.get((name, lvl), 0) and name not in R.AMMO:
				self.log_event(f"got {name} lvl {lvl}")

	def item_summary(self) -> list[str]:
		return [
			f"{t.name}:{t.level}x{t.quantity}{'*' if t.equipped else ''}"
			for t in self.view.inventory
		]

	def describe_place(self, p) -> str:
		return pos_text(self.pos, p)
