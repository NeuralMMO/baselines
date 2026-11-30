"""Live viewer: watch a Jev survivor game in the browser while it plays.

``serve()`` starts a small local web server (127.0.0.1 only), opens the browser, and
plays games when the page asks for them: the page has a setup screen (offline bot,
offline fake Jev, or real Jev), and Pause / Step / speed / Stop controls during a game.
The game runs on the main thread; the server thread only reads published snapshots.

Entry points: ``python scripts/jev_live.py`` (and the ``JevSurvivors.exe`` launcher), or
``python scripts/play_jev_agents.py --live`` for a game set up on the command line.
nmmo is imported only when a game starts.
"""

import contextlib
import json
import logging
import os
import queue
import sys
import threading
import time
import urllib.request
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from jev_agents import config as config_mod

LOG = logging.getLogger(__name__)
PAGE = Path(__file__).resolve().parent / "viewer" / "live.html"
DEFAULT_PORT = 8790
PORT_TRIES = 10
UNWATCHED_STOP = 60  # seconds without a page polling before a running game stops
KEY_NAME = "TYPESAFE_API_KEY"
# rough Jev cost of one survivor-tick, from measured request sizes (an upper-side estimate)
DOLLARS_PER_SURVIVOR_TICK = 0.000025
PROVIDERS = {
	"builtin": "Offline bot (free)",
	"fake": "Fake Jev, offline (free; random answers, tests the Jev path)",
	"systemone": "Real Jev (TypeSafe System One; costs money)",
	"random": "Random choices (free)",
}


def key_files() -> list[Path]:
	"""Where an API key file may be: this repo's .env, then a sibling Jevler2 checkout's."""
	root = config_mod.ROOT
	return [root / ".env", root.parent / "Jevler2" / ".env"]


def find_key_file() -> Path | None:
	for path in key_files():
		with contextlib.suppress(OSError):
			for line in path.read_text(encoding="utf-8").splitlines():
				name, _, value = line.strip().removeprefix("export ").partition("=")
				if name.strip() == KEY_NAME and value.strip().strip("\"'"):
					return path
	return None


class LiveState:
	"""Shared between the game (writer) and the web server (reader). Never holds the key."""

	def __init__(self):
		self.lock = threading.Lock()
		self.status = "idle"  # idle, starting, running, finished, error
		self.message = "Choose how the survivors decide, then press Start."
		self.settings: dict = {}
		self.frame: dict = {}
		self.terrain: dict = {"version": -1, "rows": []}
		self.feed: deque = deque(maxlen=500)
		self.seq = 0
		self.summary: dict = {}
		self.paused = False
		self.speed = 6.0  # ticks per second; 0 = as fast as possible
		self.steps = 0  # single steps requested while paused
		self.stop = False
		self.quit = False
		self.starts: queue.Queue = queue.Queue()
		self.last_poll = time.time()
		self.log_path = ""

	def add_feed(self, item: dict) -> None:
		with self.lock:
			self.seq += 1
			item["seq"] = self.seq
			self.feed.append(item)

	def snapshot(self, since: int) -> dict:
		with self.lock:
			self.last_poll = time.time()
			return {
				"status": self.status,
				"message": self.message,
				"settings": self.settings,
				"frame": self.frame,
				"terrain_version": self.terrain["version"],
				"feed": [f for f in self.feed if f["seq"] > since],
				"seq": self.seq,
				"paused": self.paused,
				"speed": self.speed,
				"summary": self.summary,
				"log": self.log_path,
			}


def setup_info(state: LiveState) -> dict:
	cfg = config_mod.load()
	return {
		"providers": PROVIDERS,
		"has_key": find_key_file() is not None,
		"key_files": [str(p) for p in key_files()],
		"defaults": {
			"provider": "builtin",
			"ticks": 300,
			"seed": int(cfg["seed"]),
			"decision_mode": cfg["decision_mode"],
			"budget": float(cfg["api_budget_usd"]),
			"speed": state.speed,
		},
		"survivors": int(cfg.get("character_count", 3)),
		"dollars_per_survivor_tick": DOLLARS_PER_SURVIVOR_TICK,
		"running": state.status in ("starting", "running"),
	}


def make_handler(state: LiveState):
	class Handler(BaseHTTPRequestHandler):
		def log_message(self, fmt, *args):
			pass

		def _send(self, code: int, body: bytes, kind: str) -> None:
			self.send_response(code)
			self.send_header("Content-Type", kind)
			self.send_header("Content-Length", str(len(body)))
			self.send_header("Cache-Control", "no-store")
			self.end_headers()
			self.wfile.write(body)

		def _json(self, payload, code: int = 200) -> None:
			self._send(code, json.dumps(payload).encode("utf-8"), "application/json")

		def _body(self) -> dict:
			n = int(self.headers.get("Content-Length") or 0)
			try:
				data = json.loads(self.rfile.read(n) or b"{}")
			except json.JSONDecodeError:
				return {}
			return data if isinstance(data, dict) else {}

		def do_GET(self):
			path, _, query = self.path.partition("?")
			if path in ("/", "/index.html"):
				self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
			elif path == "/api/setup":
				self._json(setup_info(state))
			elif path == "/api/frame":
				since = 0
				for part in query.split("&"):
					if part.startswith("since="):
						since = int(part[6:] or 0)
				self._json(state.snapshot(since))
			elif path == "/api/terrain":
				with state.lock:
					self._json(state.terrain)
			else:
				self._json({"error": "not found"}, 404)

		def do_POST(self):
			data = self._body()
			if self.path == "/api/start":
				if state.status in ("starting", "running"):
					self._json({"ok": False, "error": "a game is already running"}, 409)
					return
				state.starts.put((data, None))
				self._json({"ok": True})
			elif self.path == "/api/control":
				self._json(control(state, data))
			elif self.path == "/api/quit":
				state.stop = state.quit = True
				self._json({"ok": True})
			else:
				self._json({"error": "not found"}, 404)

	return Handler


def control(state: LiveState, data: dict) -> dict:
	action = data.get("action")
	with state.lock:
		if action == "pause":
			state.paused = True
		elif action == "play":
			state.paused = False
		elif action == "step":
			state.paused = True
			state.steps += 1
		elif action == "stop":
			state.stop = True
		if "speed" in data:
			with contextlib.suppress(TypeError, ValueError):
				state.speed = max(0.0, min(60.0, float(data["speed"])))
		return {"ok": True, "paused": state.paused, "speed": state.speed}


# ---------------------------------------------------------------------- the game
def game_config(settings: dict) -> dict:
	"""Page settings -> a jev_agents config (bounded, so a typo cannot run up a bill)."""
	cfg = config_mod.load()
	provider = str(settings.get("provider", "builtin"))
	if provider not in PROVIDERS:
		raise ValueError(f"unknown decision maker {provider!r}")
	if provider == "fake":
		cfg["provider"].update(adapter="systemone", fake=True)
	else:
		cfg["provider"].update(adapter=provider, fake=False)
	cfg["episode_ticks"] = max(10, min(5000, int(settings.get("ticks", 300))))
	cfg["seed"] = int(settings.get("seed", cfg["seed"]))
	if settings.get("decision_mode") in ("independent", "parallel"):
		cfg["decision_mode"] = settings["decision_mode"]
	cfg["api_budget_usd"] = max(0.0, min(5.0, float(settings.get("budget", cfg["api_budget_usd"]))))
	return cfg


def _feed_listener(state: LiveState, names: dict):
	def on_entry(entry: dict) -> None:
		kind = entry.get("kind")
		who = names.get(entry.get("character", ""), entry.get("character", ""))
		if kind == "decision":
			refl = entry.get("reflection") or {}
			probs = entry.get("probs") or {}
			top = sorted(((k, float(v)) for k, v in probs.items()), key=lambda x: -x[1])[:3]
			state.add_feed(
				{
					"kind": "decision",
					"tick": entry.get("tick"),
					"who": who,
					"personality": entry.get("personality", ""),
					"menu": entry.get("menu", ""),
					"trigger": entry.get("trigger", ""),
					"chosen": entry.get("chosen", ""),
					"desc": entry.get("chosen_desc", ""),
					"danger": entry.get("danger"),
					"true_danger": (entry.get("true_danger") or {}).get("score"),
					"fit": entry.get("fit_score"),
					"fit_of": (entry.get("fit_of") or {}).get("chosen", ""),
					"top": top,
					"adapter": entry.get("adapter", ""),
					"fallback": bool(entry.get("budget_fallback")),
					"reflected": bool(refl.get("changed")),
					"latency": entry.get("latency_ms"),
					"error": entry.get("error", ""),
				}
			)
		elif kind in ("event", "fit"):
			text = entry.get("text") or f"closing fit score {entry.get('fit_score')}"
			state.add_feed({"kind": "event", "tick": entry.get("tick"), "who": who, "text": text})

	return on_entry


def _pace(state: LiveState, started: float) -> None:
	"""Hold the game to the chosen speed; wait while paused (single steps go through)."""
	while not state.stop:
		with state.lock:
			if not state.paused:
				speed = state.speed
				break
			if state.steps > 0:
				state.steps -= 1
				return
		time.sleep(0.05)
	else:
		return
	if speed > 0:
		time.sleep(max(0.0, 1.0 / speed - (time.perf_counter() - started)))


def play(state: LiveState, settings: dict, cfg: dict | None = None) -> None:
	"""One game, published tick by tick. Runs on the main thread. ``cfg`` (from the command
	line) replaces the page's settings when given."""
	from jev_agents.world import World  # imports nmmo

	with state.lock:
		state.status, state.settings, state.summary = "starting", dict(settings), {}
		state.message = (
			"Building the world (the very first game also generates maps: about a minute)…"
		)
		state.stop, state.paused, state.steps = False, False, 0
		state.speed = max(0.0, min(60.0, float(settings.get("speed", state.speed))))
		state.feed.clear()
		state.frame = {}
	cfg = cfg or game_config(settings)
	real_jev = cfg["provider"]["adapter"] == "systemone" and not cfg["provider"].get("fake")
	if real_jev and not os.environ.get(KEY_NAME):
		key_file = find_key_file()
		if key_file is None:
			raise RuntimeError(f"No {KEY_NAME} found in: " + ", ".join(str(p) for p in key_files()))
		config_mod.load_env_file(str(key_file))
	world = World(cfg)
	names = {s.id: s.display_name for s in world.board.survivors}
	world.log.listeners.append(_feed_listener(state, names))

	def publish(w) -> None:
		frame = w.frame()
		with state.lock:
			if state.terrain["version"] != w.terrain_version:
				state.terrain = {"version": w.terrain_version, "rows": w.terrain_rows()}
			state.frame = frame

	publish(world)
	with state.lock:
		state.status = "running"
		state.message = ""
		state.log_path = str(world.log.path)
	clock = {"t": time.perf_counter()}

	def on_tick(w) -> None:
		publish(w)
		if time.time() - state.last_poll > UNWATCHED_STOP:
			state.stop = True  # nobody is watching: do not keep playing (or spending) unseen
			w.board.log_event(None, f"stopped: no viewer open for {UNWATCHED_STOP} s")
		_pace(state, clock["t"])
		clock["t"] = time.perf_counter()

	summary = world.run(on_tick=on_tick, stop=lambda: state.stop)
	publish(world)
	with state.lock:
		state.summary = summary
		state.status = "finished"
		state.message = "Stopped." if state.stop else "Game over."


class _Server(ThreadingHTTPServer):
	"""No address reuse on Windows: there it would let a second viewer share the port
	instead of finding the first one."""

	allow_reuse_address = sys.platform != "win32"
	daemon_threads = True


def _is_live_viewer(port: int) -> bool:
	"""Whether this port already serves a live viewer (rather than some other program)."""
	try:
		with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/setup", timeout=2) as r:
			data = json.loads(r.read() or b"{}")
	except (OSError, ValueError):
		return False
	return isinstance(data, dict) and "fake" in (data.get("providers") or {})


def _bind(port: int, state: LiveState, reuse: bool):
	"""(server, port), or (None, port of a running viewer to reuse). Other programs often hold
	a port (some vendor tools sit on 87xx), so the next ports are tried."""
	for candidate in range(port, port + PORT_TRIES):
		server = _try_server(candidate, state)
		if server is not None:
			return server, candidate
		if reuse and _is_live_viewer(candidate):
			return None, candidate
	raise OSError(f"no free port in {port}-{port + PORT_TRIES - 1}")


def _try_server(port: int, state: LiveState):
	try:
		return _Server(("127.0.0.1", port), make_handler(state))
	except OSError:
		return None


def serve(
	port: int = DEFAULT_PORT,
	*,
	open_browser: bool = True,
	start: dict | None = None,
	start_config: dict | None = None,
	idle_exit: float = 0.0,
) -> int:
	"""Run the live viewer until the page says Quit (or, with ``idle_exit``, until no page
	has polled for that many seconds while no game runs). Without a ``start`` game, a viewer
	that is already running is reused: the browser just opens it."""
	state = LiveState()
	server, port = _bind(port, state, reuse=start is None)
	url = f"http://127.0.0.1:{port}/"
	if server is None:
		LOG.info("live viewer already running: %s", url)
		if open_browser:
			webbrowser.open(url)
		return 0
	threading.Thread(target=server.serve_forever, daemon=True).start()
	LOG.info("live viewer: %s", url)
	if open_browser:
		webbrowser.open(url)
	if start is not None:
		state.starts.put((start, start_config))
	try:
		while not state.quit:
			try:
				settings, cfg = state.starts.get(timeout=0.5)
			except queue.Empty:
				if idle_exit and time.time() - state.last_poll > idle_exit:
					break
				continue
			try:
				play(state, settings, cfg)
			except Exception as exc:  # show it on the page, keep serving
				LOG.exception("game failed")
				with state.lock:
					state.status = "error"
					state.message = f"{type(exc).__name__}: {exc}"
	except KeyboardInterrupt:
		pass
	finally:
		server.shutdown()
	return 0
