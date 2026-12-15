"""Single-match controls for SNAP, served exclusively on this Mac."""
from __future__ import annotations

import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import signal
import subprocess
import sys
from threading import Lock

import objc
import Quartz

from src.core.effects import CARD_NAMES, DECK_NAMES, DEFAULT_DECK, DINO_TEMPO, KAZAR_COSTS
from src.core.window import find_snap_window

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).parent / "web"
ADDRESS = ("127.0.0.1", 8765)
HOST = f"{ADDRESS[0]}:{ADDRESS[1]}"
URL = f"http://{HOST}"
HOSTS = {HOST, f"localhost:{ADDRESS[1]}"}
DECK_CARDS = {
    "kazar": [CARD_NAMES[key] for key in KAZAR_COSTS],
    "dino-tempo": [CARD_NAMES[key] for key in DINO_TEMPO],
}
FILES = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
         "/app.js": ("app.js", "text/javascript")}


def readiness(root: Path) -> dict[str, bool]:
    with objc.autorelease_pool():
        screen = bool(Quartz.CGPreflightScreenCaptureAccess())
        return {
            "screen": screen,
            "mouse": bool(Quartz.CGPreflightPostEventAccess()),
            "window": screen and find_snap_window() is not None,
            "model": (root / "runs/policy-opponent.npz").is_file(),
        }


def match_data(folder: Path) -> dict:
    """Keep only the fields on the dashboard. The last log line may still be in flight."""
    match = dict(id=folder.name, deck=None, result=None, cubes=None, turn=None, scores=[], plays=[])
    try:
        result = json.loads((folder / "result.json").read_text())
        match.update(result=result.get("result"), cubes=result.get("cube_delta"))
    except (OSError, ValueError):
        pass
    try:
        lines = (folder / "decisions.jsonl").read_text().splitlines()
    except (OSError, ValueError):
        return match
    seen = set()
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        turn = event.get("turn")
        match.update(deck=event.get("deck"), turn=turn, scores=event.get("lane_scores", []))
        # A decision describes an attempted drag. Only staged plays were confirmed.
        for play in event.get("staged_plays", []):
            key = (turn, play["order"])
            if key not in seen:
                seen.add(key)
                match["plays"].append(dict(turn=turn, name=play.get("name"), lane=play["lane"],
                                           cost=play.get("cost_at_placement")))
    return match


class Dashboard:
    def __init__(self, root: Path):
        self.root = root
        self.runs = root / "runs"
        self.lock = Lock()
        self.child = None
        self.trace = None
        self.stopping = False
        self.deck = DEFAULT_DECK

    def running(self) -> bool:
        return self.child is not None and self.child.poll() is None

    def start(self, deck: str = DEFAULT_DECK) -> None:
        with self.lock:
            if self.running():
                raise ValueError("บอตกำลังเล่นอยู่")
            if deck not in DECK_NAMES:
                raise ValueError("ไม่พบแผนการเล่นสำหรับเด็คนี้")
            if not all(readiness(self.root).values()):
                raise ValueError("ยังไม่พร้อมเริ่มเกม ตรวจรายการความพร้อมอีกครั้ง")
            self.runs.mkdir(exist_ok=True)
            trace = self.runs / datetime.now().strftime("trace_%Y%m%d_%H%M%S_%f")
            command = [sys.executable, "-u", "snap.py", "play", "--execute", "--queue",
                       "--deck", deck, "--model", "runs/policy-opponent.npz", "--trace-dir", str(trace)]
            with trace.with_suffix(".log").open("xb") as log:
                self.child = subprocess.Popen(command, cwd=self.root, stdin=subprocess.DEVNULL,
                                              stdout=log, stderr=subprocess.STDOUT)
            self.trace = trace
            self.deck = deck
            self.stopping = False

    def stop(self) -> None:
        with self.lock:
            if self.running() and not self.stopping:
                # KeyboardInterrupt runs the mouse-up and capture cleanup blocks.
                self.child.send_signal(signal.SIGINT)
                self.stopping = True

    def status(self) -> dict:
        with self.lock:
            active = self.running()
            trace = self.trace
            deck = self.deck
            state = "idle"
            message = ""
            if active:
                state = "stopping" if self.stopping else "running"
            elif self.child is not None:
                if self.stopping or self.child.returncode in (-signal.SIGINT, 130):
                    state = "stopped"
                elif self.child.returncode == 0:
                    state = "finished"
                else:
                    state = "error"
                    with trace.with_suffix(".log").open("rb") as stream:
                        stream.seek(max(0, stream.seek(0, 2) - 2048))
                        lines = stream.read().decode(errors="replace").strip().splitlines()
                    if lines and not lines[-1].startswith("Decision "):
                        message = lines[-1][:300]
            checks = readiness(self.root)
        folders = sorted((p for p in self.runs.glob("trace_*")
                          if re.fullmatch(r"trace_\d{8}_\d{6}(_\d{6})?", p.name)
                          and p.is_dir() and not p.is_symlink()
                          and ((p / "decisions.jsonl").exists() or (p / "result.json").exists())),
                         reverse=True)
        if active:
            folders = [trace] + [p for p in folders if p != trace]
        return dict(state=state, message=message, checks=checks, decks=DECK_NAMES, deck=deck, deck_cards=DECK_CARDS,
                    matches=[match_data(p) for p in folders[:10]])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_body(self, code, body, content_type="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def respond(self, code, data):
        self.send_body(code, json.dumps(data, ensure_ascii=False).encode())

    def do_GET(self):
        if self.headers.get("Host") not in HOSTS:
            return self.respond(403, {})
        if self.path == "/api/status":
            return self.respond(200, self.server.dashboard.status())
        if self.path not in FILES:
            return self.respond(404, {})
        filename, content_type = FILES[self.path]
        self.send_body(200, (WEB / filename).read_bytes(), content_type)

    def do_POST(self):
        host = self.headers.get("Host")
        if (host not in HOSTS or self.headers.get("Origin") != f"http://{host}"
                or self.headers.get("X-Snap-Control") != "1"):
            return self.respond(403, {})
        dashboard = self.server.dashboard
        try:
            if self.path == "/api/start":
                dashboard.start(self.headers.get("X-Snap-Deck", DEFAULT_DECK))
            elif self.path == "/api/stop":
                dashboard.stop()
            else:
                return self.respond(404, {})
        except (ValueError, OSError) as exc:
            return self.respond(409, {"message": str(exc)})
        self.respond(200, {"ok": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", action="store_true", help="Open the dashboard in your browser")
    args = parser.parse_args()
    try:
        server = ThreadingHTTPServer(ADDRESS, Handler)
    except PermissionError:
        raise SystemExit("เปิดพอร์ตไม่ได้ ให้เปิด SNAP-Web.command จาก Finder บน Mac") from None
    except OSError as exc:
        raise SystemExit(f"เปิด {URL} ไม่ได้ ({exc}) ตรวจว่าเปิดเว็บนี้ไว้อยู่แล้วหรือไม่") from None
    with server:
        server.dashboard = dashboard = Dashboard(ROOT)
        print(f"SNAP  {URL}\nเปิด Terminal นี้ไว้ตลอดการใช้งาน กด Ctrl+C เพื่อปิดเซิร์ฟเวอร์", flush=True)
        if args.open:
            subprocess.run(["/usr/bin/open", URL], check=False)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            dashboard.stop()
            if dashboard.child is not None:
                dashboard.child.wait()


if __name__ == "__main__":
    main()
