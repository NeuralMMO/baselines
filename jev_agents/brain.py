"""AIBrain for one survivor, ported from Jevler2's scripts/ai/ai_brain.gd.

Pure: no nmmo import.

Decides when to ask (idle, every decision_interval ticks, at once when attacked), builds the
context, asks its provider (locally or over HTTP on a worker thread), runs the optional
reflection step, validates the answer against the survivor's *current* options, applies it
and writes a decision record. Failures, timeouts, malformed and stale answers are logged as
errors, never turned into silent successes.
"""

from jev_agents import prompts
from jev_agents.geometry import tiles
from jev_agents.providers import BuiltinProvider, OnlyOptionProvider, SystemOneProvider

ATTACK_REPROMPT_COOLDOWN = 3  # ticks between "you are being attacked" re-prompts
HISTORY_MAX = 12
UNSCORED = {"trade_menu", "cancel"}  # intermediate steps are not scored for personality fit
# choices the danger override leaves alone (they already deal with the danger)
SAFE_UNDER_DANGER = {
	"flee",
	"attack",
	"help",
	"decline_help",
	"protect",
	"eat",
	"heal",
	"forage",
	"drink",
}


def _add_usage(total: dict, usage) -> dict:
	out = dict(total)
	if isinstance(usage, dict):
		for k, v in usage.items():
			if isinstance(v, (int, float)) and not isinstance(v, bool):
				out[k] = int(out.get(k, 0)) + int(v)
	return out


def _find(options: list, oid: str) -> dict:
	for o in options:
		if o["id"] == oid:
			return o
	return {}


class Brain:
	def __init__(self, board, survivor, provider):
		self.board = board
		self.s = survivor
		self.provider = provider
		self.cfg = board.cfg
		self.pending = False
		self.cooldown = 0
		self.since = 0
		self.attack_waiting = False
		self.last_attack_prompt = -1000
		self.hungry = False
		self.seq = 0
		self.history: list[dict] = []
		self.fit_cache: dict = {}
		self.last_error = ""
		self._fallback = None
		self._only = OnlyOptionProvider({"adapter": "only_option"})

	# ------------------------------------------------------------ scheduling (main thread)
	def on_attacked(self) -> None:
		self.attack_waiting = True

	def tick_timers(self) -> None:
		self.cooldown = max(0, self.cooldown - 1)
		self.since += 1

	def _hungry_now(self) -> bool:
		"""Food or water just fell below ``hungry_below``: worth a decision at once.

		Neural MMO empties both in 20 ticks, so waiting for the next interval can cost HP.
		"""
		below = int(self.cfg.get("hungry_below", 35))
		me = self.s.me
		low = min(me.food, me.water) < below
		if not low:
			if min(me.food, me.water) >= below + 15:
				self.hungry = False
			return False
		if self.hungry or self.s.action.get("type") in ("forage", "drink", "eat"):
			return False
		self.hungry = True
		return True

	def due(self):
		"""(menu, trigger) when this survivor should decide now, else None."""
		s = self.s
		if self.pending or not s.alive or s.view is None:
			return None
		if (
			self.attack_waiting
			and s.under_attack()
			and self.board.tick - self.last_attack_prompt >= ATTACK_REPROMPT_COOLDOWN
		):
			self.attack_waiting = False
			self.last_attack_prompt = self.board.tick
			s.submenu = ""
			return ("action", "attacked")
		if s.current_menu() == "action" and self._hungry_now():
			return ("action", "hungry")
		if self.cooldown > 0:
			return None
		menu = s.current_menu()
		trigger = menu
		if menu == "action":
			trigger = "idle" if s.is_idle() else "interval"
			if not (s.is_idle() or self.since >= int(self.cfg["decision_interval"])):
				return None
		return (menu, trigger)

	def wants_to_join(self) -> bool:
		"""Parallel mode: join someone else's batch if a decision was coming soon anyway."""
		if self.pending or self.cooldown > 0 or not self.s.alive:
			return False
		if self.s.current_menu() != "action" or self.s.is_idle():
			return True
		return self.since >= 0.5 * int(self.cfg["decision_interval"])

	def make_context(self, menu: str, trigger: str) -> dict | None:
		self.since = 0
		ctx = self.board.build_context(self.s, menu)
		ctx["trigger"] = trigger
		if not ctx["options"]:
			if menu == "trade":
				self.s.submenu = ""
			self.cooldown = 1
			return None
		return ctx

	def uses_api(self) -> bool:
		return not self.provider.is_local()

	def local_provider(self, ctx: dict | None = None):
		"""The provider that answers right now on the main thread, or None for an API call.

		A menu with a single option is applied without asking: System One needs at least
		two criteria for a choice, and there is nothing to decide.
		"""
		if self.provider.is_local():
			return self.provider
		if ctx is not None and len(ctx["options"]) == 1:
			return self._only
		if self.board.api_budget_reached():
			if self._fallback is None:
				seed = self.board.seed + self.board.survivors.index(self.s)
				self._fallback = BuiltinProvider({"adapter": "builtin"}, seed=seed)
			return self._fallback
		return None

	# ------------------------------------------------------------ deciding (worker thread)
	def decide_remote(self, ctx: dict) -> tuple[dict, float]:
		"""The full API exchange for one decision, reflection included. Safe on a worker thread:
		only this brain's provider and fit cache are touched."""
		timeout = float(self.cfg["request_timeout"])
		res, latency = self.provider.decide(ctx, timeout)
		if res.get("error"):
			return res, latency
		return self._reflect(ctx, res, latency, timeout)

	def _reflect(self, ctx: dict, res: dict, latency: float, timeout: float) -> tuple[dict, float]:
		mode = str(self.cfg.get("reflection", "off"))
		if (
			mode == "off"
			or not isinstance(self.provider, SystemOneProvider)
			or not self.s.personality
		):
			return res, latency
		options = ctx["options"]
		first_id = str(res.get("action", ""))
		first = _find(options, first_id)
		if not first or len(options) < 2:
			return res, latency
		probs = res.get("probs", {}) or {}
		conf = float(probs.get(first_id, 0.0))
		first_type = first.get("type", "")
		type_conf = sum(
			float(p)
			for oid, p in probs.items()
			if _find(options, str(oid)).get("type") == first_type
		)
		if mode == "low" and probs and type_conf >= float(self.cfg["reflection_max_confidence"]):
			res["reflection"] = {
				"mode": mode,
				"first": first_id,
				"skipped": "confident",
				"first_conf": round(conf, 2),
				"type_conf": round(type_conf, 2),
			}
			return res, latency
		ids, types = [first_id], [first_type]
		count = max(1, int(self.cfg.get("reflection_options", 3)))
		for oid in sorted(probs, key=lambda k: float(probs[k]), reverse=True):
			if len(ids) >= count:
				break
			o = _find(options, str(oid))
			if o and o["type"] not in types and o["type"] not in UNSCORED:
				ids.append(str(oid))
				types.append(o["type"])
		if len(ids) < 2:
			res["reflection"] = {
				"mode": mode,
				"first": first_id,
				"skipped": "same_type",
				"first_conf": round(conf, 2),
				"type_conf": round(type_conf, 2),
			}
			return res, latency
		usage = _add_usage({}, res.get("usage", {}))
		fits, scored, cached, questions = {}, {}, [], {}
		for i, oid in enumerate(ids):
			o = _find(options, oid)
			c = self._cached_fit(o)
			if c >= 0:
				fits[oid] = c
				cached.append(oid)
				continue
			scored[f"fit_{i}"] = oid
			questions[f"fit_{i}"] = prompts.render(
				"reflection_fit_question.txt",
				{"name": self.s.display_name, "choice": self._fit_desc(o)},
			)
		problem = ""
		if questions:
			fctx = dict(ctx)
			if self.cfg.get("reflection_fit_context", "character") == "character" and ctx.get(
				"state_section"
			):
				fctx["state_text"] = ctx["state_section"]
			got, ms = self.provider.score_fits(fctx, questions, timeout)
			latency += ms
			usage = _add_usage(usage, got.get("usage", {}))
			for k, oid in scored.items():
				v = float(got.get("fits", {}).get(k, -1.0))
				if v >= 0:
					fits[oid] = v
					self._cache_fit(self._fit_key(_find(options, oid)), v)
			problem = str(got.get("error", "no score")) if first_id not in fits else ""
		first_fit = float(fits.get(first_id, -1.0))
		info = {
			"mode": mode,
			"first": first_id,
			"first_fit": round(first_fit, 2),
			"first_conf": round(conf, 2),
			"first_probs": probs,
			"fits": {k: round(v, 2) for k, v in fits.items()},
			"cached": cached,
			"fit_request": bool(questions),
			"variant": "note",
		}
		final = res
		if first_fit < 0:
			info["problem"] = f"reflection fit failed: {problem}"
		elif not (mode == "low" and first_fit >= float(self.cfg["reflection_fit_below"])):
			parts = [
				f"{_find(options, oid)['desc']}: situation {round(100 * float(probs.get(oid, 0.0)))}%, "
				f"personality {fits[oid]:.1f}/3"
				for oid in fits
			]
			rctx = dict(ctx)
			rctx["instructions"] = (
				ctx["instructions"]
				+ " "
				+ prompts.render(
					"reflection_note.txt", {"name": self.s.display_name, "fits": "; ".join(parts)}
				)
			)
			rctx["action_only"] = True
			again, ms = self.provider.decide(rctx, timeout)
			latency += ms
			usage = _add_usage(usage, again.get("usage", {}))
			if again.get("error"):
				info["problem"] = f"reflection re-prompt failed: {again['error']}"
			else:
				final = again
		merged = dict(res)
		merged["action"] = final.get("action", res["action"])
		merged["probs"] = final.get("probs", probs)
		merged["usage"] = usage
		info.update(
			{
				"final": merged["action"],
				"changed": merged["action"] != first_id,
				"reprompted": final is not res,
				"told": info["fits"],
			}
		)
		info.setdefault("problem", "")
		merged["reflection"] = info
		return merged, latency

	def _fit_key(self, opt: dict) -> str:
		t = opt.get("type", "")
		if t in ("eat", "heal", "equip", "harvest", "give", "sell", "buy"):
			extra = f"_p{opt['args']['price']}" if t == "sell" else ""
			return f"{t}_{opt.get('target', '')}{extra}"
		return t

	def _fit_desc(self, opt: dict) -> str:
		"""Teammates are marked, so the score judges e.g. "walk to Bram (teammate)"."""
		desc = opt.get("desc", "")
		name = opt.get("args", {}).get("person_name")
		if not name:
			return desc
		at = desc.find(name)
		return (
			desc[: at + len(name)] + " (teammate)" + desc[at + len(name) :]
			if at >= 0
			else f"{desc} (teammate)"
		)

	def _cache_fit(self, key: str, fit: float) -> None:
		if key and fit >= 0:
			self.fit_cache[key] = {"fit": fit, "t": self.board.tick}

	def _cached_fit(self, opt: dict) -> float:
		ttl = int(self.cfg.get("reflection_fit_cache_ticks", 75))
		c = self.fit_cache.get(self._fit_key(opt))
		if ttl <= 0 or not c or self.board.tick - c["t"] > ttl:
			return -1.0
		return float(c["fit"])

	# ------------------------------------------------------------ applying (main thread)
	def apply(self, res: dict, ctx: dict, latency: float, batch: dict | None = None) -> None:
		self.pending = False
		s = self.s
		self.board.add_api_usage(res.get("usage", {}))
		if res.get("error"):
			self.last_error = str(res["error"])
			self.cooldown = 3
			s.stats["errors"] += 1
			self._log(ctx, {}, latency, self.last_error, batch)
			return
		fit = float(res.get("fit", -1.0))
		fit_current = bool(res.get("fit_is_current", False))
		if fit >= 0 and not fit_current:
			self._score(ctx.get("fit_of", {}), fit)
		fresh = s.valid_options(ctx["menu"]) if s.alive else []
		chosen = _find(fresh, str(res.get("action", "")))
		note = ""
		if not chosen:
			note = f"chosen action no longer valid: {res.get('action', '')}"
			self.cooldown = 1
			s.stats["invalid"] += 1
		else:
			self.last_error = ""
			d = float(res.get("danger", -1.0))
			s.danger = max(d, 0.0)
			if (
				self.cfg.get("danger_override")
				and d >= float(self.cfg["danger_flee_threshold"])
				and chosen["type"] not in SAFE_UNDER_DANGER
			):
				flee = _find(fresh, "flee")
				if flee:
					chosen, note = flee, "danger override"
			self.seq += 1
			s.stats["decisions"] += 1
			s.last_decision = {"action": chosen["id"], "danger": d, "latency_ms": latency}
			self._remember(ctx, res, chosen, latency)
			if chosen["type"] not in UNSCORED:
				s.prev_choice = {
					"key": self.seq,
					"id": chosen["id"],
					"label": chosen["id"],
					"desc": self._fit_desc(chosen),
					"t": self.board.tick,
					"hp": s.hp,
					"trigger": ctx.get("trigger", ""),
					"fit_key": self._fit_key(chosen),
				}
				if fit_current and fit >= 0:
					self._score(s.prev_choice, fit)
			s.apply_option(chosen)
		self._log(ctx, res, latency, note, batch)

	def _score(self, of: dict, fit: float) -> None:
		if not of:
			return
		if of.get("fit_key"):
			self._cache_fit(of["fit_key"], fit)
		driven = fit >= float(self.cfg["fit_threshold"])
		for h in self.history:
			if h.get("key") == of["key"]:
				h["fit"], h["driven"] = fit, driven
		self.s.last_fit = {
			"key": of["key"],
			"action": of["id"],
			"label": of.get("label", of["id"]),
			"fit": fit,
			"driven": driven,
		}

	def _remember(self, ctx, res, chosen, latency) -> None:
		probs = res.get("probs", {}) or {}
		top = sorted(((k, float(v)) for k, v in probs.items()), key=lambda x: -x[1])[:3]
		truth = self.board.true_danger(self.s)
		self.history.append(
			{
				"t": self.board.tick,
				"menu": ctx["menu"],
				"trigger": ctx.get("trigger", ""),
				"action": chosen["id"],
				"desc": chosen["desc"],
				"top": top,
				"danger": float(res.get("danger", -1.0)),
				"true_danger": truth["score"],
				"fit": -1.0,
				"driven": False,
				"key": self.seq,
				"latency_ms": latency,
			}
		)
		del self.history[:-HISTORY_MAX]

	def _fit_of(self, ctx, res) -> dict:
		if float(res.get("fit", -1.0)) < 0:
			return {}
		of = ctx.get("fit_of", {})
		if res.get("fit_is_current"):
			of = self.s.prev_choice if self.s.prev_choice.get("key") == self.seq else {}
		return {"chosen": of["id"], "sim_t": of["t"]} if of else {}

	def _teammate_dist(self) -> int:
		if self.s.view is None:
			return 999
		return min((tiles(self.s.pos, o.pos) for o in self.s.teammates()), default=999)

	def _log(self, ctx, res, latency, error, batch) -> None:
		s = self.s
		e = s.me
		self.board.log.record(
			"decision",
			{
				"sim_t": self.board.tick,
				"tick": self.board.tick,
				"character": s.id,
				"adapter": res.get("adapter")
				or ("builtin" if res.get("budget_fallback") else self.provider.adapter),
				"model": self.provider.model,
				"menu": ctx.get("menu", ""),
				"trigger": ctx.get("trigger", ""),
				"state": ctx.get("state_text", ""),
				"options": [o["id"] for o in ctx.get("options", [])],
				"chosen": res.get("action", ""),
				"chosen_desc": _find(ctx.get("options", []), str(res.get("action", ""))).get(
					"desc", ""
				),
				"probs": res.get("probs", {}),
				"danger": res.get("danger", -1.0),
				"true_danger": self.board.true_danger(s),
				"fit_score": res.get("fit", -1.0),
				"fit_of": self._fit_of(ctx, res),
				"personality": s.personality_label,
				"hp": e.hp,
				"food": e.food,
				"water": e.water,
				"gold": e.gold,
				"levels": dict(e.levels),
				"goal_done": round(self.board.goal_done, 3),
				"pos": [e.row, e.col],
				"inventory": s.item_summary(),
				"equipment": {"held": e.held, "ammo": e.ammo, "armor": list(e.armor)},
				"nearest_teammate_tiles": self._teammate_dist(),
				"usage": res.get("usage", {}),
				"batch": batch or {},
				"budget_fallback": bool(res.get("budget_fallback", False)),
				"reflection": res.get("reflection", {}),
				"latency_ms": round(latency, 1),
				"valid": error == "" and str(res.get("action", "")) != "",
				"error": error,
			},
		)

	# ------------------------------------------------------------ end of episode
	def closing_fit_context(self) -> dict | None:
		"""The last choice has no later decision to carry its fit score: ask for it alone."""
		prev = self.s.prev_choice
		if (
			not prev
			or self.s.last_fit.get("key") == prev["key"]
			or not isinstance(self.provider, SystemOneProvider)
		):
			return None
		if self.board.api_budget_reached():
			return None
		ctx = self.board.build_context(self.s, "action", force_fit=True)
		return ctx if ctx.get("fit_instructions") else None

	def closing_fit_done(self, res: dict, latency: float) -> None:
		self.board.add_api_usage(res.get("usage", {}))
		prev = dict(self.s.prev_choice)
		fit = float(res.get("fit", -1.0))
		if fit >= 0:
			self._score(prev, fit)
		self.board.log.record(
			"fit",
			{
				"sim_t": self.board.tick,
				"tick": self.board.tick,
				"character": self.s.id,
				"personality": self.s.personality_label,
				"fit_score": fit,
				"fit_of": {"chosen": prev.get("id", ""), "sim_t": prev.get("t", 0)},
				"trigger": "episode_end",
				"usage": res.get("usage", {}),
				"latency_ms": round(latency, 1),
				"error": str(res.get("error", "")),
			},
		)
