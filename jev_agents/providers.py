"""Decision backends. Add one by subclassing ``Provider`` and adding it to ``ADAPTERS``.

A provider answers locally (``is_local`` -> ``decide_local``) or over the network
(``decide``, ``score_fit``, ``score_fits``, ``decide_batch``), always with one of the
option ids it was given. ``jev_agents.brain`` still checks the id against the
survivor's options at apply time.

ctx (built by ``Board.build_context``): {menu, char_id, char_name, state_shared,
state_section, state_text, state, instructions, options[{id, type, target, desc, dist,
args}], danger_instructions, danger_levels, fit_instructions, fit_levels, fit_of, trigger}
"""

import os
import random

from llm_harness.systemone import DEFAULT_BASE_URL, SystemOneClient, SystemOneError

DEFAULT_MODEL = "jev-latest"


class Provider:
	def __init__(self, cfg: dict | None = None):
		self.cfg = dict(cfg or {})

	def is_local(self) -> bool:
		return False

	@property
	def adapter(self) -> str:
		return str(self.cfg.get("adapter", "builtin"))

	@property
	def model(self) -> str:
		return str(self.cfg.get("model", ""))

	def decide_local(self, ctx: dict) -> dict:
		return {"error": "not a local provider"}


class OnlyOptionProvider(Provider):
	"""Applies the single option of a one-option menu: there is nothing to ask."""

	def is_local(self) -> bool:
		return True

	def decide_local(self, ctx: dict) -> dict:
		return {"action": ctx["options"][0]["id"], "probs": {}, "danger": -1.0}


class RandomProvider(Provider):
	"""Uniform over the valid options: the floor for comparisons."""

	def __init__(self, cfg=None, seed: int = 0):
		super().__init__(cfg)
		self.rng = random.Random(seed)

	def is_local(self) -> bool:
		return True

	def decide_local(self, ctx: dict) -> dict:
		return {"action": self.rng.choice(ctx["options"])["id"], "probs": {}, "danger": -1.0}


# ---------------------------------------------------------------------- System One
class SystemOneProvider(Provider):
	"""TypeSafe System One (Jev): a ``choice`` question over the valid options, a ``score``
	question for perceived danger and one for how well the previous choice fit the
	personality. Same request shapes as Jevler2's SystemOneProvider; the HTTP client is
	``llm_harness.systemone.SystemOneClient``."""

	def __init__(self, cfg=None, transport=None):
		super().__init__(cfg)
		self._transport = transport
		self._client = None

	def client(self) -> SystemOneClient:
		if self._client is None:
			key = str(self.cfg.get("api_key", "")) or os.environ.get(
				str(self.cfg.get("api_key_env", "TYPESAFE_API_KEY")), ""
			)
			url = str(self.cfg.get("url") or DEFAULT_BASE_URL)
			base = url[: -len("/v1/systemone")] if url.endswith("/v1/systemone") else url
			self._client = SystemOneClient(
				api_key=key or None,
				base_url=base,
				model=self.model or DEFAULT_MODEL,
				timeout=float(self.cfg.get("timeout", 8.0)),
				max_retries=int(self.cfg.get("retries", 1)),
				transport=self._transport,
			)
		return self._client

	@property
	def model(self) -> str:
		return str(self.cfg.get("model") or DEFAULT_MODEL)

	def _ask(self, state: str, questions: dict) -> tuple[dict, float]:
		"""(response dict or {"error"}, latency_ms). Never raises."""
		try:
			r = self.client().system_one(state, questions)
		except SystemOneError as exc:
			return {"error": str(exc)}, 0.0
		usage = {"input_tokens": r.input_tokens, "output_tokens": r.output_tokens}
		return {"answers": r.answers, "usage": usage}, r.latency_ms

	# ------------------------------------------------------------------ request bodies
	@staticmethod
	def action_questions(ctx: dict, suffix: str = "") -> dict:
		criteria = {o["id"]: o["desc"] for o in ctx["options"]}
		qs = {
			"action" + suffix: {
				"type": "choice",
				"instructions": ctx["instructions"],
				"criteria": criteria,
			}
		}
		if not ctx.get("action_only"):
			qs["danger" + suffix] = {
				"type": "score",
				"instructions": ctx["danger_instructions"],
				"criteria": ctx["danger_levels"],
			}
			if ctx.get("fit_instructions"):
				qs["fit" + suffix] = {
					"type": "score",
					"instructions": ctx["fit_instructions"],
					"criteria": ctx["fit_levels"],
				}
		return qs

	@staticmethod
	def read_answers(answers: dict, suffix: str = "") -> dict:
		a = answers.get("action" + suffix)
		if not isinstance(a, dict) or not isinstance(a.get("choice"), str):
			return {"error": f"no action answer{' for ' + suffix[1:] if suffix else ''}"}
		out = {
			"action": a["choice"],
			"probs": a.get("probabilities", {}) or {},
			"confidence": a.get("confidence", -1),
			"danger": -1.0,
		}
		for key in ("danger", "fit"):
			ans = answers.get(key + suffix)
			if isinstance(ans, dict) and isinstance(ans.get("score"), (int, float)):
				out[key] = float(ans["score"])
		return out

	# ------------------------------------------------------------------ calls
	def decide(self, ctx: dict, timeout: float) -> tuple[dict, float]:
		got, ms = self._ask(ctx["state_text"], self.action_questions(ctx))
		if got.get("error"):
			return got, ms
		out = self.read_answers(got["answers"])
		out["usage"] = got["usage"]
		return out, ms

	def score_fit(self, ctx: dict, timeout: float) -> tuple[dict, float]:
		q = {
			"fit": {
				"type": "score",
				"instructions": ctx["fit_instructions"],
				"criteria": ctx["fit_levels"],
			}
		}
		got, ms = self._ask(ctx["state_text"], q)
		if got.get("error"):
			return got, ms
		fit = got["answers"].get("fit", {})
		return {"fit": float(fit.get("score", -1.0)), "usage": got["usage"]}, ms

	def score_fits(self, ctx: dict, questions: dict, timeout: float) -> tuple[dict, float]:
		qs = {
			k: {"type": "score", "instructions": v, "criteria": ctx["fit_levels"]}
			for k, v in questions.items()
		}
		got, ms = self._ask(ctx["state_text"], qs)
		if got.get("error"):
			return got, ms
		fits = {}
		for k in questions:
			a = got["answers"].get(k, {})
			fits[k] = float(a.get("score", -1.0)) if isinstance(a, dict) else -1.0
		return {"fits": fits, "usage": got["usage"]}, ms

	def decide_batch(self, ctxs: list[dict], timeout: float) -> tuple[dict, float]:
		"""Parallel mode: the shared state once, each survivor's section and questions."""
		parts = [ctxs[0]["state_shared"]]
		questions = {}
		for ctx in ctxs:
			parts.append(f"## {ctx['char_name']}\n{ctx['state_section']}")
			questions.update(self.action_questions(ctx, "_" + ctx["char_id"]))
		got, ms = self._ask("\n\n".join(parts), questions)
		if got.get("error"):
			return {c["char_id"]: {"error": got["error"]} for c in ctxs}, ms
		out = {"_usage": got["usage"]}
		for ctx in ctxs:
			out[ctx["char_id"]] = self.read_answers(got["answers"], "_" + ctx["char_id"])
		return out, ms


# ---------------------------------------------------------------------- offline bot
# share of current HP a personality accepts losing in a fight
RISK = {
	"aggressive": 1.0,
	"cautious": 0.3,
	"altruist": 0.6,
	"greedy": 0.5,
	"loner": 0.5,
	"researcher": 0.5,
	"farmer": 0.4,
}
EAT_BELOW = {"cautious": 55, "aggressive": 25}
HARVEST_TASTE = {"farmer": ("fish", "herb"), "greedy": ("ore", "crystal"), "researcher": ()}


class BuiltinProvider(Provider):
	"""Offline heuristic player (Jevler2's BuiltinProvider, for Neural MMO 2.1 options).

	The baseline, the test backend and the fallback once the API budget is spent. The
	personality preset nudges choices; a choice a personality rule changed is reported
	as personality-driven (fit 3, else 1), scored on the decision itself.
	"""

	def __init__(self, cfg=None, seed: int = 0):
		super().__init__(cfg)
		self.rng = random.Random(seed)
		self._driven = False
		self._want = ""
		self._explore = None

	def is_local(self) -> bool:
		return True

	def decide_local(self, ctx: dict) -> dict:
		self._driven = False
		opts, s = ctx["options"], ctx["state"]
		if ctx["menu"] == "help":
			pick = self._help(s, opts)
		elif ctx["menu"] == "trade":
			pick = self._trade(opts)
		else:
			pick = self._act(s, opts)
		pick = pick or opts[0]
		fit = 3.0 if self._driven else 1.0
		return {
			"action": pick["id"],
			"probs": {},
			"danger": self._danger(s),
			"fit": fit,
			"fit_is_current": True,
		}

	# ------------------------------------------------------------------ helpers
	@staticmethod
	def _danger(s: dict) -> float:
		low = min(s["food"], s["water"])
		if s["threat_dist"] <= 2 or s["hp"] < 25 or low == 0:
			return 3.0
		if s["threat_dist"] <= 4 or s["hp"] < 40 or low < 15:
			return 2.0
		if s["threat_dist"] <= 7 or s["hp"] < 70 or low < 50:
			return 1.0
		return 0.0

	@staticmethod
	def _all(opts, kind):
		return [o for o in opts if o["type"] == kind]

	def _first(self, opts, kind):
		found = self._all(opts, kind)
		return found[0] if found else None

	def _drive(self, o):
		if o:
			self._driven = True
		return o

	def _help(self, s, opts):
		p = s["personality"]
		base = s["hp"] > 50 and s["help_dist"] < 25
		join = base
		if p == "altruist":
			join = s["hp"] > 30
		elif p == "aggressive":
			join = s["hp"] > 40 and s["help_need"] == "fight"
		elif p == "cautious":
			join = s["hp"] > 80 and s["threat_dist"] > 8
		elif p in ("greedy", "loner"):
			join = False
		self._driven = join != base
		return self._first(opts, "help" if join else "decline_help")

	def _trade(self, opts):
		want, self._want = self._want, ""
		sells = self._all(opts, "sell")
		if want == "sell" and sells:
			self._driven = True
			return max(sells, key=lambda o: o["args"]["price"])
		return self._first(opts, "cancel")

	def _fights(self, s, opts, risk: float):
		good = []
		for o in self._all(opts, "attack"):
			f = o["args"]["preview"]
			if f["out"] > 0 and f["loss"] < s["hp"] * risk:
				good.append((f["hits"], o["dist"], o))
		good.sort(key=lambda x: (x[0], x[1]))
		return [g[2] for g in good]

	def _survive(self, s, opts):
		p = s["personality"]
		below = EAT_BELOW.get(p, 40)
		heal = self._first(opts, "heal")
		if heal and s["hp"] < 45:
			return heal
		low = min(s["food"], s["water"])
		if low >= below:
			return None
		eat = self._first(opts, "eat")
		if eat and low < 25:
			return eat
		want = "forage" if s["food"] <= s["water"] else "drink"
		pick = self._first(opts, want) or self._first(
			opts, "drink" if want == "forage" else "forage"
		)
		if pick and low >= 40:
			return self._drive(pick)  # a cautious survivor tops up early
		return pick or eat

	def _danger_choice(self, s, opts):
		p = s["personality"]
		flee = self._first(opts, "flee")
		attacks = self._all(opts, "attack")
		if not flee or not attacks:
			return None
		worst = max((o["args"]["preview"]["loss"] for o in attacks if o["dist"] <= 5), default=0)
		if worst >= s["hp"] * (1.3 if p == "aggressive" else 0.9):
			ask = self._first(opts, "request_help")
			if ask and p in ("altruist", "cautious"):
				return self._drive(ask)
			return flee
		if p == "cautious" and worst >= s["hp"] * 0.4:
			return self._drive(flee)
		return None

	def _social(self, s, opts):
		p = s["personality"]
		if p == "altruist":
			protect = self._first(opts, "protect")
			if protect and s["hp"] > 35:
				return self._drive(protect)
			for o in self._all(opts, "give"):
				if (
					o["target"] in ("ration", "potion")
					and "their" in o["desc"]
					and self.rng.random() < 0.3
				):
					return self._drive(o)
		if p == "aggressive":
			protect = self._first(opts, "protect")
			if protect and s["hp"] > 50:
				return protect
		return None

	def _work(self, s, opts):
		p = s["personality"]
		harvests = self._all(opts, "harvest")
		fights = self._fights(s, opts, RISK.get(p, 0.5))
		if p == "aggressive" and fights:
			best = max(fights, key=lambda o: o["args"]["lvl"])
			return self._drive(best) if best is not fights[0] else best
		needed = [o for o in harvests if o["target"] in s.get("goal_needs", ())]
		if needed and p != "loner":
			return needed[0]  # the group goal comes first, except for a loner
		taste = HARVEST_TASTE.get(p)
		if taste:
			liked = [o for o in harvests if o["target"] in taste]
			if liked:
				return self._drive(liked[0]) if liked[0] is not harvests[0] else liked[0]
		if fights and (not harvests or self.rng.random() < 0.4):
			return fights[0]
		if harvests:
			return self.rng.choice(harvests[:2]) if p == "researcher" else harvests[0]
		return fights[0] if fights else None

	def _wander(self, s, opts):
		p = s["personality"]
		go = self._all(opts, "go_to")
		if go and p == "cautious" and min(o["dist"] for o in go) > 8:
			return self._drive(min(go, key=lambda o: o["dist"]))
		if go and p != "loner" and min(o["dist"] for o in go) > 20 and self.rng.random() < 0.3:
			return min(go, key=lambda o: o["dist"])
		rest = self._first(opts, "rest")
		if rest and s["hp"] < (85 if p == "cautious" else 60) and s["threat_dist"] > 6:
			return rest
		explores = self._all(opts, "explore")
		if explores:
			ids = [o["id"] for o in explores]
			if self._explore not in ids or self.rng.random() < 0.25:
				self._explore = self.rng.choice(ids)
			return next(o for o in explores if o["id"] == self._explore)
		return None

	def _act(self, s, opts):
		for step in (self._survive, self._danger_choice, self._social):
			pick = step(s, opts)
			if pick:
				return pick
		for equip in self._all(opts, "equip"):
			if not equip["args"].get("replaces"):
				return equip  # fill empty slots; replacing gear is left to System One
		p = s["personality"]
		trade = self._first(opts, "trade_menu")
		if trade and p == "greedy" and self.rng.random() < 0.15:
			self._want = "sell"
			return self._drive(trade)
		top_up = [o for o in opts if o["type"] in ("forage", "drink")]
		if top_up and min(s["food"], s["water"]) < 70:
			return top_up[0]
		return self._work(s, opts) or self._wander(s, opts)


ADAPTERS = {
	"builtin": BuiltinProvider,
	"random": RandomProvider,
	"systemone": SystemOneProvider,
}


def make_provider(cfg: dict, seed: int = 0) -> Provider:
	adapter = str(cfg.get("adapter", "builtin"))
	cls = ADAPTERS.get(adapter)
	if cls is None:
		raise ValueError(f"unknown provider adapter {adapter!r} (known: {', '.join(ADAPTERS)})")
	if cls is SystemOneProvider:
		transport = None
		if cfg.get("fake"):
			from jev_agents.fake import FakeTransport

			transport = FakeTransport(seed)
		return SystemOneProvider(cfg, transport=transport)
	return cls(cfg, seed=seed)
