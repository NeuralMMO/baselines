"""Board: the survivors, their brains and everything between them (Jevler2's world.gd).

Pure: it never imports nmmo. ``jev_agents.world`` feeds it one ``View`` per survivor per
tick and sends the actions it returns to the environment; tests feed it hand-built views.

It builds decision contexts from the prompt files, computes true danger, routes help
requests, tracks API spend, and schedules decisions in ``pause`` (the world waits) or
``live`` time mode, with ``independent`` or ``parallel`` (batched) requests.
"""

import random
from concurrent.futures import ThreadPoolExecutor

from jev_agents import prompts
from jev_agents import rules as R
from jev_agents.brain import Brain
from jev_agents.geometry import chebyshev, pos_text, tiles
from jev_agents.providers import SystemOneProvider, make_provider
from jev_agents.survivor import NEED_TEXT, Survivor

HELP_TTL = 40  # ticks a help request stays open
DANGER_HORIZON = 10  # ticks looked ahead by true_danger


class Board:
	def __init__(self, cfg: dict, log, terrain, personalities: dict):
		self.cfg = cfg
		self.seed = int(cfg["seed"])
		self.log = log
		self.terrain = terrain
		self.tick = 0
		self.goal_text = cfg.get("goal_text", "")
		self.goal_progress = ""
		self.goal_done = 0.0
		self.goal_needs: list[str] = []  # resource kinds the unfinished goal lines need
		prompts.set_dir(cfg.get("prompts_dir", "jev_agents/prompts"))
		roster = cfg["characters"][: int(cfg.get("character_count", len(cfg["characters"])))]
		rng = random.Random(self.seed)
		pool = [p for p in cfg["personality_pool"] if p in personalities]
		rng.shuffle(pool)
		self.survivors: list[Survivor] = []
		self.brains: list[Brain] = []
		for i, ch in enumerate(roster):
			label = ch.get("personality", "random")
			if label == "random":
				label = pool[i % len(pool)] if pool else ""
			text = personalities.get(label, label if label not in ("", "none") else "")
			shown = label if label in personalities else ("custom" if text else "none")
			s = Survivor(self, ch["name"].lower(), ch["name"], shown, text)
			pcfg = dict(cfg["provider"])
			pcfg.update(ch.get("provider", {}))
			self.survivors.append(s)
			self.brains.append(Brain(self, s, make_provider(pcfg, seed=self.seed * 31 + i)))
		self.help_requests: list[dict] = []
		self.api_input_tokens = 0
		self.api_requests = 0
		self._budget_logged = False
		self.batches = 0
		self.pool = ThreadPoolExecutor(max_workers=max(4, len(self.survivors)))
		self.futures: list = []

	# ------------------------------------------------------------------ lookups
	def by_id(self, cid: str) -> Survivor:
		return next(s for s in self.survivors if s.id == cid)

	def brain_of(self, s: Survivor) -> Brain:
		return self.brains[self.survivors.index(s)]

	def log_event(self, s: Survivor | None, text: str) -> None:
		self.log.record(
			"event",
			{"sim_t": self.tick, "tick": self.tick, "character": s.id if s else "", "text": text},
		)

	def on_attacked(self, s: Survivor) -> None:
		self.brain_of(s).on_attacked()

	def alive(self) -> list[Survivor]:
		return [s for s in self.survivors if s.alive]

	# ------------------------------------------------------------------ API spend
	def add_api_usage(self, usage) -> None:
		if isinstance(usage, dict) and usage:
			self.api_input_tokens += int(usage.get("input_tokens", 0))

	def api_spent_usd(self) -> float:
		return self.api_input_tokens * float(self.cfg["api_price_per_million"]) / 1e6

	def api_budget_reached(self) -> bool:
		cap = float(self.cfg.get("api_budget_usd", 0.0))
		reached = cap > 0 and self.api_spent_usd() >= cap
		if reached and not self._budget_logged:
			self._budget_logged = True
			self.log_event(None, f"API budget of ${cap:.4f} reached: switching to the offline bot.")
		return reached

	# ------------------------------------------------------------------ help requests
	def post_help(self, s: Survivor, need: str) -> None:
		threats = s.threats_near(s.pos, 4)
		lvl = max((b.level for b in threats), default=0)
		info = f"HP {s.hp}, food {s.me.food}, water {s.me.water}"
		if lvl:
			info += f", creature lvl {lvl} close"
		req = {"from": s.id, "need": need, "tick": self.tick, "info": info}
		s.my_request = req
		self.help_requests.append(req)
		s.log_event(f"asked everyone for help {NEED_TEXT[need]}")
		for other in s.teammates():
			if need == "food" and not (other.count("ration") or other.count("potion")):
				continue  # only someone with food to spare can answer
			other.help_inbox.append(req)

	def cancel_help(self, s: Survivor) -> None:
		for other in self.survivors:
			other.help_inbox = [r for r in other.help_inbox if r["from"] != s.id]
		s.my_request = None

	def _expire_help(self) -> None:
		for s in self.survivors:
			req = s.my_request
			if not req:
				continue
			age = self.tick - req["tick"]
			solved = s.me.food >= 50 if req["need"] == "food" else not s.threats_near(s.pos, 6)
			if age > HELP_TTL or (age >= 5 and solved):
				self.cancel_help(s)

	# ------------------------------------------------------------------ danger
	def true_danger(self, s: Survivor) -> dict:
		"""Expected HP loss over the next DANGER_HORIZON ticks if the survivor stands still:
		creatures that will fight it (Jevler2's true_danger, with nmmo's damage formula), plus
		starvation and thirst once food or water reaches 0."""
		if not s.alive or s.view is None:
			return {"expected_damage": 100.0, "ratio": 1.0, "score": 3.0}
		me = s.me
		dmg = 0.0
		for b in s.npcs():
			coming = b.npc_type == 3 or b.target_id == me.id
			if not coming:
				continue
			t_reach = max(0, chebyshev(s.pos, b.pos) - R.ATTACK_REACH)
			dmg += b.dmg_in * max(0, DANGER_HORIZON - t_reach)
		for level in (me.food, me.water):
			empty_in = -(-level // R.FOOD_LOSS)
			dmg += R.STARVE_DAMAGE * max(0, DANGER_HORIZON - empty_in)
		ratio = dmg / max(s.hp, 10)
		score = round(min(max(ratio / 0.2, 0), 3), 2)
		return {"expected_damage": round(dmg, 1), "ratio": round(ratio, 2), "score": score}

	# ------------------------------------------------------------------ context
	def _skills(self, s: Survivor) -> str:
		lv = s.me.levels
		order = (
			"melee",
			"range",
			"mage",
			"fishing",
			"herbalism",
			"prospecting",
			"carving",
			"alchemy",
		)
		return ", ".join(f"{k} {lv[k]}" for k in order if k in lv)

	def _gear(self, s: Survivor) -> str:
		me = s.me
		parts = []
		if me.held:
			parts.append(f"{me.held} lvl {me.held_level} (in hand)")
		parts += list(me.armor)
		if me.ammo:
			parts.append(f"{me.ammo} (ammunition)")
		gear = ", ".join(parts) if parts else "nothing equipped"
		return f"{gear} | attack {me.attack}, defense {me.defense}"

	def _inventory(self, s: Survivor) -> str:
		parts = []
		for t in s.view.inventory:
			label = f"{t.name} lvl {t.level}" + (f" x{t.quantity}" if t.quantity > 1 else "")
			if t.equipped:
				label += " (equipped)"
			if t.listed:
				label += " (on the market)"
			parts.append(label)
		free = "" if s.view.inventory_space else " | full"
		return (", ".join(parts) if parts else "nothing") + free

	def _nearby(self, s: Survivor) -> str:
		groups = []
		places = []
		for kind, res in R.RESOURCES.items():
			found = s.known(kind)
			if found:
				_d, p, m = found[0]
				label = f"{res.label} {pos_text(s.pos, p)}"
				age = self.tick - m["seen"]
				if age > 0:
					label += f" (seen {age} ticks ago)"
				places.append(label)
		if places:
			groups.append(", ".join(places))
		creatures = []
		for b in s.npcs()[:4]:
			kind = R.NPC_TYPES.get(b.npc_type, "creature").upper()
			fighting = " fighting you" if b.target_id == s.me.id else ""
			creatures.append(f"{kind} lvl{b.level} hp{b.hp}{fighting} {pos_text(s.pos, b.pos)}")
		if creatures:
			groups.append(", ".join(creatures))
		return " | ".join(groups) if groups else "nothing in view"

	def _people(self, s: Survivor) -> str:
		out = []
		for o in self.survivors:
			if o is s:
				continue
			if not o.alive or o.view is None:
				out.append(f"{o.display_name} DEAD")
				continue
			om = o.me
			flag = " UNDER ATTACK" if o.under_attack() else ""
			out.append(
				f"{o.display_name} hp{om.hp} food{om.food} water{om.water}{flag} {pos_text(s.pos, o.pos)}"
			)
		return ", ".join(out) if out else "nobody"

	@staticmethod
	def _recent(s: Survivor) -> str:
		merged = []
		for line in s.recent:
			t = line[line.find("]") + 2 :] if line.startswith("[") else line
			if merged and merged[-1][0] == t:
				merged[-1][1] += 1
			else:
				merged.append([t, 1])
		if not merged:
			return "nothing yet"
		return " | ".join(t if n == 1 else f"{t} (x{n})" for t, n in merged)

	@staticmethod
	def first_sentence(text: str) -> str:
		cut = text.find(". ")
		return (text if cut == -1 else text[:cut]).rstrip(".")

	def _prev_when(self, s: Survivor) -> str:
		prev = s.prev_choice
		if not prev:
			return ""
		note = {
			"attacked": "; just after being attacked",
			"help": "; answering a help request",
		}.get(prev.get("trigger", ""), "")
		ago = self.tick - prev["t"]
		return f"{'just now' if ago < 1 else f'{ago} ticks ago'} at HP {prev['hp']}{note}"

	def _values(self, s: Survivor) -> dict:
		me = s.me
		under = ""
		if s.under_attack():
			under = (
				f"\nUNDER ATTACK: {s.last_hit['by']} hit you for {s.last_hit['amount']} damage "
				f"in the last 5 ticks (HP now {s.hp})."
			)
		note = f"{s.display_name}'s personality: {self.first_sentence(s.personality)}."
		v = {
			"name": s.display_name,
			"tick": self.tick,
			"episode_ticks": self.cfg["episode_ticks"],
			"goal": self.goal_text or "stay alive",
			"goal_progress": self.goal_progress or "-",
			"hp": me.hp,
			"food": me.food,
			"water": me.water,
			"gold": me.gold,
			"current_action": s.status_line(),
			"skills": self._skills(s),
			"gear": self._gear(s),
			"inventory": self._inventory(s),
			"nearby": self._nearby(s),
			"people": self._people(s),
			"help_requests": "",
			"recent_events": self._recent(s),
			"personality": s.personality,
			"personality_block": f" Personality: {s.personality}" if s.personality else "",
			"personality_note": note if s.personality else "",
			"under_attack": under,
			"attack_note": f"{s.display_name} is being attacked. " if s.under_attack() else "",
			"prev_choice": s.prev_choice.get("desc", ""),
			"prev_when": self._prev_when(s),
		}
		if s.help_inbox:
			lines = []
			for r in s.help_inbox:
				who = self.by_id(r["from"])
				lines.append(
					f"{who.display_name} needs help {NEED_TEXT[r['need']]} ({r['info']}, "
					f"{pos_text(s.pos, who.pos)})"
				)
			v["help_requests"] = "\nHelp requests: " + "; ".join(lines)
		return v

	def _bot_state(self, s: Survivor) -> dict:
		"""The plain numbers the offline bot reads (never sent to the API)."""
		me = s.me
		threats = [chebyshev(s.pos, b.pos) for b in s.npcs() if s.hostile(b)]
		return {
			"hp": me.hp,
			"food": me.food,
			"water": me.water,
			"gold": me.gold,
			"personality": s.personality_label,
			"threat_dist": min(threats, default=99),
			"in_combat": me.in_combat,
			"combat": me.combat_level,
			"held": me.held,
			"rations": s.count("ration"),
			"potions": s.count("potion"),
			"help_need": "",
			"help_dist": 99,
			"goal_needs": list(self.goal_needs),
		}

	def build_context(self, s: Survivor, menu: str, force_fit: bool = False) -> dict:
		options = s.valid_options(menu)
		v = self._values(s)
		state = self._bot_state(s)
		if menu == "help" and s.help_inbox:
			req = s.help_inbox[0]
			who = self.by_id(req["from"])
			state["help_need"] = req["need"]
			state["help_dist"] = tiles(s.pos, who.pos)
			v.update(
				{
					"requester": who.display_name,
					"need": NEED_TEXT[req["need"]],
					"requester_info": req["info"],
					"help_cost": " and HP" if req["need"] == "fight" else " and one of your items",
				}
			)
		question = {"help": "help_question.txt", "trade": "trade_question.txt"}.get(
			menu, "action_question.txt"
		)
		shared = prompts.render("state_shared.txt", v)
		section = prompts.render("state_character.txt", v)
		ctx = {
			"menu": menu,
			"char_id": s.id,
			"char_name": s.display_name,
			"state_shared": shared,
			"state_section": section,
			"state_text": shared + "\n\n" + section,
			"state": state,
			"instructions": prompts.render(question, v),
			"options": options,
			"danger_instructions": prompts.render("danger_question.txt", v),
			"danger_levels": prompts.lines("danger_levels.txt"),
			"fit_instructions": "",
			"fit_levels": prompts.lines("fit_levels.txt"),
			"fit_of": {},
		}
		prev = s.prev_choice
		if prev and (force_fit or s.last_fit.get("key") != prev["key"]):
			ctx["fit_instructions"] = prompts.render("fit_question.txt", v)
			ctx["fit_of"] = dict(prev)
		return ctx

	# ------------------------------------------------------------------ scheduling
	def observe(self, tick: int, views: dict, terrain=None) -> None:
		"""Take this tick's views (survivor id -> View) before deciding."""
		self.tick = tick
		if terrain is not None:
			self.terrain = terrain
		for s in self.survivors:
			if s.id in views:
				s.observe(views[s.id])
		self._expire_help()

	def decide(self) -> None:
		self._collect(block=False)
		self._schedule()
		if self.cfg.get("time_mode", "pause") == "pause":
			self._collect(block=True)

	def actions(self) -> dict:
		"""nmmo agent id -> action dict for this tick."""
		out = {s.ent_id: s.next_action() for s in self.survivors if s.alive}
		for b in self.brains:
			b.tick_timers()
		return out

	def _schedule(self) -> None:
		remote = []
		for b in self.brains:
			due = b.due()
			if not due:
				continue
			ctx = b.make_context(*due)
			if ctx is None:
				continue
			local = b.local_provider(ctx)
			if local is not None:
				res = local.decide_local(ctx)
				if local is not b.provider:
					res.setdefault("budget_fallback", local.adapter == "builtin")
					res["adapter"] = local.adapter
				b.apply(res, ctx, 0.0)
				continue
			remote.append((b, ctx))
		if not remote:
			return
		parallel = self.cfg.get("decision_mode") == "parallel"
		if parallel and all(isinstance(b.provider, SystemOneProvider) for b, _ in remote):
			joined = {id(b) for b, _ in remote}
			for b in self.brains:
				if id(b) in joined or not isinstance(b.provider, SystemOneProvider):
					continue
				if b.wants_to_join():
					ctx = b.make_context(b.s.current_menu(), "batch")
					if ctx and len(ctx["options"]) > 1:
						remote.append((b, ctx))
			self._send_batch(remote)
			return
		for b, ctx in remote:
			b.pending = True
			self.api_requests += 1
			self.futures.append(("one", self.pool.submit(b.decide_remote, ctx), b, ctx))

	def _send_batch(self, members: list) -> None:
		self.batches += 1
		info = {"id": self.batches, "size": len(members), "members": [b.s.id for b, _ in members]}
		for b, _ in members:
			b.pending = True
		self.api_requests += 1
		provider = members[0][0].provider
		ctxs = [c for _, c in members]
		fut = self.pool.submit(provider.decide_batch, ctxs, float(self.cfg["request_timeout"]))
		self.futures.append(("batch", fut, members, info))

	def _collect(self, block: bool) -> None:
		keep = []
		for item in self.futures:
			fut = item[1]
			if not (block or fut.done()):
				keep.append(item)
				continue
			try:
				res, latency = fut.result()
			except Exception as ex:  # a bug in a worker must not hang the game
				res, latency = {"error": f"worker failed: {type(ex).__name__}: {ex}"}, 0.0
			if item[0] == "one":
				_, _, b, ctx = item
				b.apply(res, ctx, latency)
				continue
			_, _, members, info = item
			usage = res.get("_usage", {}) if isinstance(res, dict) else {}
			self.add_api_usage(usage)
			info = dict(info, usage=usage, latency_ms=round(latency, 1))
			for b, ctx in members:
				r = res.get(b.s.id) if isinstance(res, dict) else None
				r = dict(r or {"error": "missing from batch reply"})
				r.pop("usage", None)
				b.apply(r, ctx, latency, batch=info)
		self.futures = keep

	def closing_fits(self) -> None:
		"""Score each survivor's last choice, which no later decision carries."""
		self._collect(block=True)
		jobs = []
		for b in self.brains:
			ctx = b.closing_fit_context()
			if ctx:
				self.api_requests += 1
				timeout = float(self.cfg["request_timeout"])
				jobs.append((b, self.pool.submit(b.provider.score_fit, ctx, timeout)))
		for b, fut in jobs:
			res, latency = fut.result()
			b.closing_fit_done(res, latency)

	def close(self) -> None:
		self.pool.shutdown(wait=True)

	def summary(self) -> dict:
		return {
			"tick": self.tick,
			"goal": self.goal_text,
			"goal_progress": self.goal_progress,
			"goal_done": round(self.goal_done, 3),
			"alive": len(self.alive()),
			"survivors": [
				{
					"character": s.id,
					"personality": s.personality_label,
					"alive": s.alive,
					"hp": s.hp,
					"food": s.me.food if s.view else 0,
					"water": s.me.water if s.view else 0,
					"gold": s.me.gold if s.view else 0,
					"levels": dict(s.me.levels) if s.view else {},
					**s.stats,
				}
				for s in self.survivors
			],
			"api_requests": self.api_requests,
			"api_input_tokens": self.api_input_tokens,
			"api_spent_usd": round(self.api_spent_usd(), 6),
			"batches": self.batches,
		}
