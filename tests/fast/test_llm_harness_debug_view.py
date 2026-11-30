import json
import urllib.error
import urllib.request

from llm_harness.debug_view import DebugView


def post(url: str, body: bytes, headers: dict | None = None) -> tuple[int, dict]:
	request = urllib.request.Request(url, data=body, headers=headers or {}, method="POST")
	try:
		with urllib.request.urlopen(request, timeout=2) as response:
			return response.status, json.loads(response.read())
	except urllib.error.HTTPError as exc:
		with exc:
			return exc.code, json.loads(exc.read())


def test_malformed_control_input_returns_400_not_500():
	view = DebugView(port=0)
	view.start()
	base = f"http://127.0.0.1:{view._server.server_port}"
	try:
		bad_length = post(base + "/api/control", b"{}", {"Content-Length": "not-a-number"})
		assert bad_length == (400, {"error": "invalid Content-Length"})

		bad_json = post(base + "/api/control", b"{oops")
		assert bad_json == (400, {"error": "invalid JSON"})

		bad_delay = post(base + "/api/control", json.dumps({"delay": "soon"}).encode())
		assert bad_delay == (400, {"error": "step and delay must be numbers"})

		bad_step = post(base + "/api/control", json.dumps({"step": "many"}).encode())
		assert bad_step == (400, {"error": "step and delay must be numbers"})
	finally:
		view.close()


def test_valid_control_input_is_applied():
	view = DebugView(port=0)
	view.start()
	base = f"http://127.0.0.1:{view._server.server_port}"
	try:
		status, control = post(
			base + "/api/control",
			json.dumps({"pause": True, "step": 2, "delay": 0.5}).encode(),
		)

		assert status == 200
		assert control == {"paused": True, "delay": 0.5, "finished": False}
		assert view.steps == 2
	finally:
		view.close()
