"""A tiny loopback web server for watching a live harness episode.

Standard library only: ``http.server``, polling JSON and a self-contained HTML
page. The runner publishes frames; the browser reads them and sends pause,
step and speed controls back. No websockets, no third-party package and no
external assets, so the view works offline on the machine running the agent.

The server binds 127.0.0.1 only. Frames contain the state, questions and
answers but never the API key — that lives in ``SystemOneClient``.
"""

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DEFAULT_PORT = 8765
HISTORY = 200

PAGE = Path(__file__).with_name("debug_view.html")


class DebugView:
	"""Publishes frames and gates the runner when the browser asks it to."""

	def __init__(self, port: int = DEFAULT_PORT, history: int = HISTORY) -> None:
		self.port = port
		self.condition = threading.Condition()
		self.frames: deque[dict] = deque(maxlen=history)
		self.sequence = 0
		self.paused = False
		self.steps = 0
		self.delay = 0.0
		self.finished = False
		self._server: ThreadingHTTPServer | None = None
		self._thread: threading.Thread | None = None

	def start(self) -> str:
		"""Start serving in a daemon thread and return the page URL."""
		view = self
		page = PAGE.read_text(encoding="utf-8")

		class Handler(BaseHTTPRequestHandler):
			def log_message(self, _format: str, *_args) -> None:
				"""Keep the terminal's run summary readable."""

			def do_GET(self) -> None:
				parsed = urlparse(self.path)
				if parsed.path == "/":
					self._send(200, page.encode(), "text/html; charset=utf-8")
					return
				if parsed.path == "/api/frame":
					query = parse_qs(parsed.query)
					since = _first_int(query, "since", -1)
					with view.condition:
						new = [frame for frame in view.frames if frame["seq"] > since]
						control = view.control()
					self._send_json(200, {"frames": new, **control})
					return
				self._send(404, b"not found", "text/plain; charset=utf-8")

			def do_POST(self) -> None:
				if urlparse(self.path).path != "/api/control":
					self._send(404, b"not found", "text/plain; charset=utf-8")
					return
				try:
					length = int(self.headers.get("Content-Length", 0) or 0)
				except ValueError:
					self._send_json(400, {"error": "invalid Content-Length"})
					return
				try:
					body = json.loads(self.rfile.read(length) or b"{}")
				except json.JSONDecodeError:
					self._send_json(400, {"error": "invalid JSON"})
					return
				if not isinstance(body, dict):
					self._send_json(400, {"error": "expected an object"})
					return

				try:
					step = max(0, int(body["step"])) if "step" in body else None
					delay = float(body["delay"]) if "delay" in body else None
				except (TypeError, ValueError):
					self._send_json(400, {"error": "step and delay must be numbers"})
					return

				with view.condition:
					if "pause" in body:
						view.paused = bool(body["pause"])
					if step is not None:
						view.steps += step
						view.paused = True
					if delay is not None:
						view.delay = max(0.0, min(2.0, delay))
					control = view.control()
					view.condition.notify_all()
				self._send_json(200, control)

			def _send(self, status: int, body: bytes, content_type: str) -> None:
				self.send_response(status)
				self.send_header("Content-Type", content_type)
				self.send_header("Content-Length", str(len(body)))
				self.send_header("Cache-Control", "no-store")
				self.end_headers()
				self.wfile.write(body)

			def _send_json(self, status: int, data: dict) -> None:
				self._send(status, json.dumps(data).encode(), "application/json; charset=utf-8")

		self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
		self._server.daemon_threads = True
		self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
		self._thread.start()
		return f"http://127.0.0.1:{self.port}/"

	def publish(self, frames: list[dict]) -> None:
		"""Add one tick's frames, each with a sequence number for polling."""
		with self.condition:
			for frame in frames:
				self.frames.append({"seq": self.sequence, **frame})
				self.sequence += 1

	def wait_for_go(self) -> None:
		"""Block while paused, or for one tick if a Step was requested."""
		with self.condition:
			while self.paused and self.steps <= 0:
				self.condition.wait(timeout=0.5)
			if self.paused and self.steps > 0:
				self.steps -= 1
			delay = self.delay
		if delay:
			time.sleep(delay)

	def finish(self) -> None:
		"""Mark the episode done so the page stops waiting for new frames."""
		with self.condition:
			self.finished = True
			self.condition.notify_all()

	def control(self) -> dict:
		"""Current control state; caller holds ``condition``."""
		return {"paused": self.paused, "delay": self.delay, "finished": self.finished}

	def close(self) -> None:
		if self._server is not None:
			self._server.shutdown()
			self._server.server_close()
			self._server = None
		if self._thread is not None:
			self._thread.join(timeout=2)
			self._thread = None


def _first_int(query: dict, name: str, default: int) -> int:
	try:
		return int(query.get(name, [default])[0])
	except (TypeError, ValueError):
		return default
