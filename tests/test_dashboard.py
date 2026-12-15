import io
import json
from pathlib import Path
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools.dashboard import Dashboard, Handler, HOST, URL, match_data, readiness


class MemoryConnection:
    """Drive the real HTTP parser without binding a network port."""
    def __init__(self, request):
        self.request = io.BytesIO(request.encode())
        self.response = bytearray()

    def makefile(self, *args):
        return self.request

    def sendall(self, data):
        self.response.extend(data)


class DashboardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.controller = Dashboard(self.root)

    def request(self, method, path, host=HOST, origin=URL, marker="1", deck=None):
        deck_header = f"X-Snap-Deck: {deck}\r\n" if deck is not None else ""
        connection = MemoryConnection(
            f"{method} {path} HTTP/1.1\r\nHost: {host}\r\nOrigin: {origin}\r\n"
            f"X-Snap-Control: {marker}\r\n{deck_header}Content-Length: 0\r\n\r\n"
        )
        Handler(connection, ("127.0.0.1", 12345), SimpleNamespace(dashboard=self.controller))
        head, data = connection.response.split(b"\r\n\r\n", 1)
        return int(head.split()[1]), bytes(data)

    def test_page_and_history_are_read_only(self):
        with patch.object(self.controller, "start") as start:
            for route, content in (("/", b"SNAP Control"), ("/app.js", b"/api/status"), ("/app.css", b".hero")):
                code, body = self.request("GET", route)
                self.assertEqual(code, 200)
                self.assertIn(content, body)
            self.assertEqual(self.request("GET", "/api/start")[0], 404)
            self.assertEqual(self.request("GET", "/../snap.py")[0], 404)
            self.assertEqual(self.request("GET", "/api/status", host="other.test")[0], 403)
            start.assert_not_called()

    def test_controls_reject_cross_origin_or_unexpected_actions(self):
        with patch.object(self.controller, "start") as start:
            for options in (dict(host="other.test"), dict(origin="null"), dict(origin="https://example.org"),
                            dict(marker=""), dict(host="localhost:8765", origin=URL)):
                self.assertEqual(self.request("POST", "/api/start", **options)[0], 403)
            self.assertEqual(self.request("POST", "/api/start?model=foo")[0], 404)
            start.assert_not_called()
            self.assertEqual(self.request("POST", "/api/start", host="localhost:8765",
                                          origin="http://localhost:8765")[0], 200)
            start.assert_called_once_with("kazar")

    @patch("tools.dashboard.subprocess.Popen")
    @patch("tools.dashboard.find_snap_window")
    @patch("tools.dashboard.Quartz.CGPreflightPostEventAccess", return_value=True)
    @patch("tools.dashboard.Quartz.CGPreflightScreenCaptureAccess", return_value=False)
    def test_access_failure_blocks_start(self, screen, mouse, window, popen):
        self.assertFalse(readiness(self.root)["window"])
        self.assertEqual(self.request("POST", "/api/start")[0], 409)
        window.assert_not_called()
        popen.assert_not_called()

    @patch("tools.dashboard.readiness", return_value={"screen": True, "mouse": True, "window": True, "model": True})
    @patch("tools.dashboard.subprocess.Popen")
    def test_one_match_only_and_stop(self, popen, ready):
        child = popen.return_value
        child.poll.return_value = None
        self.assertEqual(self.request("POST", "/api/start")[0], 200)
        self.assertEqual(self.request("POST", "/api/start")[0], 409)
        popen.assert_called_once()
        args = popen.call_args.args[0]
        self.assertEqual(args[2:-1], ["snap.py", "play", "--execute", "--queue",
                                       "--deck", "kazar", "--model", "runs/policy-opponent.npz", "--trace-dir"])
        self.assertEqual(Path(args[-1]).parent, self.root / "runs")
        code, payload = self.request("GET", "/api/status")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(payload)["state"], "running")
        self.assertEqual(len(json.loads(payload)["matches"]), 1)
        self.assertEqual(self.request("POST", "/api/stop")[0], 200)
        self.controller.stop()
        child.send_signal.assert_called_once_with(signal.SIGINT)
        self.assertEqual(self.controller.status()["state"], "stopping")
        child.poll.return_value = child.returncode = 130
        self.assertEqual(self.controller.status()["state"], "stopped")

    @patch("tools.dashboard.readiness", return_value={"screen": True, "mouse": True, "window": True, "model": True})
    @patch("tools.dashboard.subprocess.Popen")
    def test_deck_choices_are_validated_and_fixed_while_running(self, popen, ready):
        status = self.controller.status()
        self.assertEqual(status["deck"], "kazar")
        self.assertEqual(len(status["deck_cards"]["kazar"]), 12)
        self.assertIn("Squirrel Girl", status["deck_cards"]["kazar"])
        self.assertIn("Devil Dinosaur", status["deck_cards"]["dino-tempo"])
        self.assertEqual(self.request("POST", "/api/start", deck="--execute")[0], 409)
        popen.assert_not_called()
        popen.return_value.poll.return_value = None
        self.assertEqual(self.request("POST", "/api/start", deck="dino-tempo")[0], 200)
        args = popen.call_args.args[0]
        self.assertEqual(args[args.index("--deck") + 1], "dino-tempo")
        self.assertEqual(self.request("POST", "/api/start", deck="kazar")[0], 409)
        self.assertEqual(self.controller.status()["deck"], "dino-tempo")

    @patch("tools.dashboard.readiness", return_value={"screen": True, "mouse": True, "window": True, "model": True})
    def test_confirmed_plays_and_partial_history(self, ready):
        folder = self.root / "runs/trace_20261214_115214"
        folder.mkdir(parents=True)
        event = {"turn": 1, "action": "Play slot 1 in lane 1", "staged_plays": []}
        log = folder / "decisions.jsonl"
        log.write_text(json.dumps(event) + "\n")
        self.assertEqual(match_data(folder)["plays"], [])
        self.assertIsNone(match_data(folder)["deck"])
        event["deck"] = "kazar"
        event["staged_plays"] = [{"order": 1, "name": "Iceman", "lane": 1, "cost_at_placement": 1}]
        with log.open("a") as out:
            out.write((json.dumps(event) + "\n") * 2 + '{"turn":')
        (folder / "result.json").write_text('{"result":"VICTORY","cube_delta":null}')
        match, = self.controller.status()["matches"]
        self.assertEqual(match["result"], "VICTORY")
        self.assertEqual(match["deck"], "kazar")
        self.assertIsNone(match["cubes"])
        self.assertEqual(match["plays"], [{"lane": 1, "name": "Iceman", "turn": 1, "cost": 1}])

    @patch("tools.dashboard.readiness", return_value={"screen": True, "mouse": True, "window": True, "model": True})
    @patch("tools.dashboard.subprocess.Popen")
    def test_display_process_error_and_allow_restart(self, popen, ready):
        def fail(command, **kwargs):
            kwargs["stdout"].write(b"SNAP lost focus. No further input sent.\n")
            return Mock(returncode=1, poll=lambda: 1)
        popen.side_effect = fail
        self.controller.start()
        info = self.controller.status()
        self.assertEqual(info["state"], "error")
        self.assertIn("lost focus", info["message"])
        self.controller.start()
        self.assertEqual(popen.call_count, 2)
