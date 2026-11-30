"""World: one Neural MMO 2.1 game with Jev-controlled survivors. The nmmo boundary.

This is the only ``jev_agents`` module that imports nmmo, so keep it out of the fast
test lane. It builds the environment (the harness config, nmmo's own ``TeamLoader`` so
the group starts together, and the group goal as team tasks), turns each observation
into a ``View``, hands the views to the ``Board`` and steps the environment with the
actions the board returns.
"""

import time

import nmmo
import numpy as np
from nmmo.lib import material
from nmmo.lib.team_helper import TeamLoader
from nmmo.systems import combat
from nmmo.systems import item as nmmo_item
from nmmo.systems.item import ItemState
from nmmo.task import base_predicates as bp
from nmmo.task.group import Group
from nmmo.task.predicate_api import AND, make_predicate
from nmmo.task.task_spec import TaskSpec, make_task_from_spec

from jev_agents import config as config_mod
from jev_agents import rules as R
from jev_agents.board import Board
from jev_agents.decision_log import DecisionLog
from jev_agents.view import Being, Body, Offer, Thing, View
from llm_harness.actions import options_from_masks
from llm_harness.env import HarnessConfig

ITEM_COLS = ItemState.State.attr_name_to_col
SKILLS = ("melee", "range", "mage", "fishing", "herbalism", "prospecting", "carving", "alchemy")
STYLES = ("melee", "range", "mage")
TEAM = "survivors"
# indices into the Price argument (gold = index + 1)
SELL_PRICE_INDEX = tuple(p - 1 for p in (5, 10, 20))
GIFT_GOLD_INDEX = (4,)

_DAMAGE = {
	"melee": ("PROGRESSION_MELEE_BASE_DAMAGE", "PROGRESSION_MELEE_LEVEL_DAMAGE"),
	"range": ("PROGRESSION_RANGE_BASE_DAMAGE", "PROGRESSION_RANGE_LEVEL_DAMAGE"),
	"mage": ("PROGRESSION_MAGE_BASE_DAMAGE", "PROGRESSION_MAGE_LEVEL_DAMAGE"),
}


def check_ids() -> None:
	"""Fail fast if jev_agents.rules drifted from the installed nmmo."""
	for name, idx in (
		("Water", R.WATER),
		("Foilage", R.FOLIAGE),
		("Herb", R.HERB),
		("Fish", R.FISH),
	):
		assert getattr(material, name).index == idx, f"material {name} is not {idx}"
	assert {m.index for m in material.Impassible} == set(R.IMPASSABLE)
	for type_id, name in R.ITEM_NAMES.items():
		cls = getattr(nmmo_item, name.capitalize(), None)
		assert cls is not None and type_id == cls.ITEM_TYPE_ID, f"item {name} is not {type_id}"


def offense(config, attacker, style: str) -> int:
	"""Attack before the target's defense, as ``nmmo.systems.combat.attack`` adds it up."""
	base_key, level_key = _DAMAGE[style]
	value = getattr(config, base_key)
	if attacker.is_player:
		value += getattr(config, level_key) * getattr(attacker.skills, style).level.val
	if attacker.is_npc and config.EQUIPMENT_SYSTEM_ENABLED:
		value = 0
	if config.EQUIPMENT_SYSTEM_ENABLED:
		value += attacker.equipment.total(lambda e: getattr(e, f"{style}_attack"))
	return int(value)


def preview_damage(config, attacker, target, style: str) -> int:
	"""One hit's damage, computed exactly as ``nmmo.systems.combat.attack`` does but
	without applying it or firing ammunition."""
	if attacker is None or target is None:
		return 0
	skill = getattr(attacker.skills, style)
	attack = offense(config, attacker, style)
	defense = 0
	if config.PROGRESSION_SYSTEM_ENABLED and target.is_player:
		defense = config.PROGRESSION_BASE_DEFENSE + config.PROGRESSION_LEVEL_DEFENSE * combat.level(
			target.skills
		)
	if config.EQUIPMENT_SYSTEM_ENABLED:
		defense += target.equipment.total(lambda e: getattr(e, f"{style}_defense"))
	multiplier = combat.damage_multiplier(config, skill, target)
	dmg = config.COMBAT_DAMAGE_FORMULA(
		attack, defense, multiplier, config.COMBAT_MINIMUM_DAMAGE_PROPORTION
	)
	return max(int(dmg), 0)


def _item_name(item) -> str:
	return type(item).__name__.lower() if item is not None else ""


def make_goal(goal: list[dict], agents: list[int]) -> list:
	"""One ``HarvestItem`` predicate per goal line, all on the team as a whole.

	nmmo allows one task per agent, so the task is their ``AND`` (progress = the least
	finished part); the parts are kept to report progress line by line.
	"""
	harvest = make_predicate(bp.HarvestItem)
	team = Group(agents)
	return [
		harvest(
			team,
			item=getattr(nmmo_item, g["item"]),
			level=int(g["level"]),
			quantity=int(g["quantity"]),
		)
		for g in goal
	]


class World:
	def __init__(self, cfg: dict, log=None):
		check_ids()
		self.cfg = cfg
		self.seed = int(cfg["seed"])
		n = int(cfg.get("character_count", len(cfg["characters"])))
		self.agent_ids = list(range(1, n + 1))
		ncfg = HarnessConfig(n, int(cfg["episode_ticks"]) + 1)
		ncfg.set("NPC_N", int(cfg.get("npc_count", 2 * n)))
		if cfg.get("group_spawn", True):
			ncfg.set("TEAMS", {TEAM: list(self.agent_ids)})
			ncfg.set("PLAYER_LOADER", TeamLoader)
		self.ncfg = ncfg
		self.env = nmmo.Env(ncfg, seed=self.seed)
		self.goal = list(cfg.get("goal", []))
		self.goal_parts: list = []
		self.obs, _ = self.env.reset(
			seed=self.seed, map_id=int(cfg.get("map_id", 1)), make_task_fn=self._tasks
		)
		self.realm = self.env.realm
		self.terrain = self._full_terrain()
		self.log = log or DecisionLog(config_mod.ROOT / cfg.get("log_dir", "runs/jev_agents"))
		cfg = dict(cfg, goal_text=self._goal_text())
		self.board = Board(cfg, self.log, self.terrain, config_mod.personalities())
		for s, agent_id in zip(self.board.survivors, self.agent_ids, strict=True):
			s.ent_id = agent_id
		self.tick = 0
		self.terrain_version = 0  # bumps whenever a seen tile changes (for the live view)

	# ------------------------------------------------------------------ goal
	def _tasks(self):
		self.goal_parts = make_goal(self.goal, self.agent_ids)
		if not self.goal_parts:
			return make_task_from_spec(self.agent_ids, [])
		combined = self.goal_parts[0] if len(self.goal_parts) == 1 else AND(*self.goal_parts)
		spec = TaskSpec(eval_fn=None, eval_fn_kwargs={}, predicate=combined, reward_to="team")
		return make_task_from_spec({TEAM: list(self.agent_ids)}, [spec])

	def _goal_text(self) -> str:
		if not self.goal:
			return ""
		return "together, harvest " + ", ".join(g["label"] for g in self.goal)

	def _update_goal(self) -> None:
		gs = self.env.game_state
		if gs is None or not self.goal:
			return
		parts, done = [], []
		for g, pred in zip(self.goal, self.goal_parts, strict=True):
			p = float(pred(gs))
			done.append(p)
			parts.append(f"{g['label'].split(' (')[0]} {round(p * g['quantity'])}/{g['quantity']}")
		self.board.goal_done = sum(done) / len(done)
		self.board.goal_needs = [
			R.YIELD_SOURCE.get(g["item"].lower(), "")
			for g, p in zip(self.goal, done, strict=True)
			if p < 1.0
		]
		finished = " - DONE" if all(p >= 1.0 for p in done) else ""
		self.board.goal_progress = ", ".join(parts) + finished

	# ------------------------------------------------------------------ terrain
	def _full_terrain(self):
		tiles = self.realm.map.tiles
		grid = np.zeros(tiles.shape, dtype=np.int16)
		for r in range(tiles.shape[0]):
			for c in range(tiles.shape[1]):
				grid[r, c] = tiles[r, c].material_id.val
		return grid

	def _refresh_terrain(self) -> None:
		"""Resource tiles deplete and regrow; refresh the windows the survivors can see."""
		tiles = self.realm.map.tiles
		size = tiles.shape[0]
		for s in self.board.survivors:
			if not s.alive or s.view is None:
				continue
			r0, c0 = s.pos
			for r in range(max(0, r0 - R.VISION), min(size, r0 + R.VISION + 1)):
				for c in range(max(0, c0 - R.VISION), min(size, c0 + R.VISION + 1)):
					mat = tiles[r, c].material_id.val
					if self.terrain[r, c] != mat:
						self.terrain[r, c] = mat
						self.terrain_version += 1

	def log_event_stop(self) -> None:
		self.board.log_event(None, f"stopped by the viewer at tick {self.tick}")

	# ------------------------------------------------------------------ live view
	def terrain_rows(self) -> list[str]:
		"""The terrain as one hex digit (material id) per tile, row by row."""
		digits = "0123456789abcdef"
		return ["".join(digits[int(m) & 15] for m in row) for row in self.terrain]

	def frame(self) -> dict:
		"""Everything the live view draws for the current tick (spectator view: all creatures)."""
		b = self.board
		survivors = [self._survivor_frame(s) for s in b.survivors]
		npcs = []
		for ent in self.realm.npcs.values():
			if ent.alive:
				target = getattr(ent, "target", None)
				npcs.append(
					{
						"id": int(ent.ent_id),
						"r": int(ent.pos[0]),
						"c": int(ent.pos[1]),
						"type": R.NPC_TYPES.get(int(ent.npc_type.val), "creature"),
						"level": int(ent.attack_level),
						"hp": int(ent.health.val),
						"fighting": int(target.ent_id) if target is not None else 0,
					}
				)
		return {
			"tick": self.tick,
			"ticks": int(self.cfg["episode_ticks"]),
			"goal": b.goal_text,
			"goal_progress": b.goal_progress,
			"goal_done": round(b.goal_done, 3),
			"spent": round(b.api_spent_usd(), 5),
			"requests": b.api_requests,
			"budget": float(self.cfg.get("api_budget_usd", 0)),
			"terrain_version": self.terrain_version,
			"survivors": survivors,
			"npcs": npcs,
		}

	def _survivor_frame(self, s) -> dict:
		me = s.view.me if s.view else None
		a = s.action
		target = None
		if a.get("args", {}).get("pos"):
			target = list(a["args"]["pos"])
		elif a.get("goal"):
			target = list(a["goal"])
		elif a.get("args", {}).get("person"):
			other = self.board.by_id(a["args"]["person"])
			target = list(other.pos) if other.view else None
		elif a.get("args", {}).get("ent"):
			npc = s.being(a["args"]["ent"]) if s.view else None
			target = list(npc.pos) if npc else None
		last = s.last_decision or {}
		return {
			"id": s.id,
			"name": s.display_name,
			"personality": s.personality_label,
			"personality_text": self.board.first_sentence(s.personality) if s.personality else "",
			"alive": s.alive,
			"r": me.row if me else 0,
			"c": me.col if me else 0,
			"hp": me.hp if me else 0,
			"food": me.food if me else 0,
			"water": me.water if me else 0,
			"gold": me.gold if me else 0,
			"held": me.held if me else "",
			"levels": dict(me.levels) if me else {},
			"doing": s.status_line(),
			"type": a.get("type", ""),
			"target": target,
			"path": [list(p) for p in (a.get("path") or [])[:20]],
			"under_attack": s.under_attack(),
			"asking": bool(s.my_request),
			"inbox": len(s.help_inbox),
			"danger": round(s.danger, 2),
			"true_danger": self.board.true_danger(s)["score"] if s.view else 0,
			"fit": s.last_fit.get("fit") if s.last_fit else None,
			"fit_of": s.last_fit.get("action", "") if s.last_fit else "",
			"last": last.get("action", ""),
			"stats": dict(s.stats),
		}

	# ------------------------------------------------------------------ views
	def _body(self, ent) -> Body:
		eq = ent.equipment
		held = eq.held.item
		style = R.WEAPONS.get(_item_name(held), "melee")
		armor = tuple(_item_name(slot.item) for slot in (eq.hat, eq.top, eq.bottom) if slot.item)
		attack = offense(self.ncfg, ent, style)
		defense = (
			self.ncfg.PROGRESSION_BASE_DEFENSE
			+ self.ncfg.PROGRESSION_LEVEL_DEFENSE * combat.level(ent.skills)
		)
		defense += eq.total(lambda e: e.melee_defense)
		return Body(
			id=int(ent.ent_id),
			row=int(ent.pos[0]),
			col=int(ent.pos[1]),
			hp=int(ent.health.val),
			food=int(ent.food.val),
			water=int(ent.water.val),
			gold=int(ent.gold.val),
			alive=bool(ent.alive),
			in_combat=bool(ent.in_combat),
			attacker_id=int(ent.attacker_id.val),
			time_alive=int(ent.history.time_alive.val),
			levels={k: int(getattr(ent, f"{k}_level").val) for k in SKILLS},
			held=_item_name(held),
			held_level=int(held.level.val) if held else 0,
			ammo=_item_name(eq.ammunition.item),
			armor=armor,
			attack=attack,
			defense=int(defense),
		)

	def _beings(self, me, ob) -> list:
		my_style = R.WEAPONS.get(_item_name(me.equipment.held.item), "melee")
		out = []
		for index, eid in enumerate(ob.entities.ids):
			eid = int(eid)
			if eid == 0 or eid == me.ent_id:
				continue
			e = self.realm.entity_or_none(eid)
			if e is None or not e.alive:
				continue
			if e.is_npc:
				style = e.skills.style.__name__.lower()
				target = getattr(e, "target", None)
				being = Being(
					id=eid,
					index=index,
					kind="npc",
					row=int(e.pos[0]),
					col=int(e.pos[1]),
					hp=int(e.health.val),
					level=int(e.attack_level),
					npc_type=int(e.npc_type.val),
					style=style,
					target_id=int(target.ent_id) if target is not None else 0,
					dmg_out=preview_damage(self.ncfg, me, e, my_style),
					dmg_in=preview_damage(self.ncfg, e, me, style) if e.npc_type.val != 1 else 0,
				)
			else:
				being = Being(eid, index, "player", int(e.pos[0]), int(e.pos[1]), int(e.health.val))
			out.append(being)
		out.sort(key=lambda b: (max(abs(b.row - me.pos[0]), abs(b.col - me.pos[1])), b.id))
		return out

	@staticmethod
	def _inventory(ob) -> list:
		inv = ob.inventory
		if inv is None:
			return []
		out = []
		for slot in range(inv.len):
			row = inv.values[slot]
			name = R.ITEM_NAMES.get(int(row[ITEM_COLS["type_id"]]))
			if not name:
				continue
			out.append(
				Thing(
					slot=slot,
					name=name,
					level=int(row[ITEM_COLS["level"]]),
					quantity=int(row[ITEM_COLS["quantity"]]),
					equipped=bool(row[ITEM_COLS["equipped"]]),
					listed=int(row[ITEM_COLS["listed_price"]]) > 0,
				)
			)
		return out

	@staticmethod
	def _market(ob, gold: int, own_ids: set) -> list:
		market = ob.market
		if market is None:
			return []
		out = []
		for index in range(market.len):
			row = market.values[index]
			price = int(row[ITEM_COLS["listed_price"]])
			name = R.ITEM_NAMES.get(int(row[ITEM_COLS["type_id"]]))
			if not name or price <= 0 or price > gold or int(row[ITEM_COLS["owner_id"]]) in own_ids:
				continue
			out.append(Offer(index, name, int(row[ITEM_COLS["level"]]), price))
		out.sort(key=lambda o: (o.price, o.index))
		return out[:12]

	def _view(self, s) -> View:
		ent = self.realm.players.get(s.ent_id) if s.ent_id in self.realm.players else None
		if ent is None or not ent.alive or s.ent_id not in self.obs:
			last = s.view.me if s.view else Body(s.ent_id, 0, 0, 0, 0, 0, 0)
			dead = Body(**{**last.__dict__, "alive": False, "hp": 0})
			return View(self.tick, dead)
		ob = self.env.obs[s.ent_id]
		beings = self._beings(ent, ob)
		inventory = self._inventory(ob)
		market = self._market(ob, int(ent.gold.val), {s.ent_id})
		legal = options_from_masks(
			self.obs[s.ent_id]["ActionTargets"],
			targets=[b.index for b in beings],
			market_rows=[o.index for o in market],
			max_targets=16,
			max_give_items=12,
			max_give_targets=8,
			max_sell_items=12,
			max_buy=12,
			sell_prices=SELL_PRICE_INDEX,
			give_gold_prices=GIFT_GOLD_INDEX,
		)
		return View(
			tick=self.tick,
			me=self._body(ent),
			beings=beings,
			inventory=inventory,
			market=market,
			legal=legal,
			inventory_space=bool(ent.inventory.space),
		)

	# ------------------------------------------------------------------ loop
	def step(self) -> None:
		views = {s.id: self._view(s) for s in self.board.survivors}
		self.board.observe(self.tick, views, self.terrain)
		self._update_goal()
		self.board.decide()
		actions = {aid: act for aid, act in self.board.actions().items() if aid in self.env.agents}
		self.obs, _rewards, _term, _trunc, _info = self.env.step(actions)
		self.tick += 1
		self._refresh_terrain()

	def run(self, ticks: int | None = None, on_tick=None, stop=None) -> dict:
		"""Play to ``ticks``, until everyone is dead, or until ``stop()`` returns true."""
		ticks = int(ticks or self.cfg["episode_ticks"])
		safe_cfg = {k: v for k, v in self.cfg.items() if k != "provider"}
		provider = {k: v for k, v in self.cfg["provider"].items() if k != "api_key"}
		roster = [
			{"character": s.id, "name": s.display_name, "personality": s.personality_label}
			for s in self.board.survivors
		]
		self.log.record(
			"session",
			{
				"sim_t": 0,
				"config": safe_cfg,
				"provider": provider,
				"roster": roster,
				"game": "nmmo 2.1",
			},
		)
		live = self.cfg.get("time_mode", "pause") == "live"
		tick_s = float(self.cfg.get("tick_seconds", 0.6))
		try:
			while self.tick < ticks and self.board.alive() and self.env.agents:
				if stop is not None and stop():
					self.log_event_stop()
					break
				t0 = time.perf_counter()
				self.step()
				if on_tick:
					on_tick(self)
				if live:
					time.sleep(max(0.0, tick_s - (time.perf_counter() - t0)))
			views = {s.id: self._view(s) for s in self.board.survivors}
			self.board.observe(self.tick, views, self.terrain)
			self._update_goal()
			self.board.closing_fits()
		finally:
			self.board.close()
		out = self.board.summary()
		self.log.record("episode_end", dict(out, sim_t=self.tick))
		return out
