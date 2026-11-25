"""Loopback-only teleoperation station. Devices stay closed until Initialize."""

import argparse
import json
import os
import secrets
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from teleop_station import TeleopStation

HERE = Path(__file__).resolve().parent
STATIC = {"/": ("teleop.html", "text/html; charset=utf-8"),
          "/teleop": ("teleop.html", "text/html; charset=utf-8"),
          "/teleop.js": ("teleop.js", "application/javascript"),
          "/style.css": ("style.css", "text/css"), "/icons.svg": ("icons.svg", "image/svg+xml")}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, code, data, typ):
        self.send_response(code)
        for k, v in {"Content-Type": typ, "Content-Length": str(len(data)), "Cache-Control": "no-store",
                     "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
                     "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"}.items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def trusted(self):
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1:
            return False
        host, _, port = hosts[0].partition(":")
        return (host in {"localhost", "127.0.0.1"} and 1 <= len(port) <= 5 and port.isascii()
                and port.isdecimal() and 0 < int(port) < 65536)

    def do_GET(self):
        if not self.trusted():
            return self.send(403, b"", "text/plain")
        path = urlsplit(self.path).path
        station = self.server.station
        if path in STATIC:
            name, typ = STATIC[path]
            return self.send(200, (HERE / name).read_bytes(), typ)
        if path == "/api/teleop":
            station.last_seen = time.monotonic()
            return self.send(200, json.dumps(dict(**station.status(), token=station.key)).encode(), "application/json")
        if path == "/teleop/frame":
            with station.lock:
                data = station.jpeg if time.monotonic() - station.stamp < .65 else None
            return self.send(200 if data else 503, data or b"", "image/jpeg")
        self.send(404, b"", "text/plain")

    def do_POST(self):
        station = self.server.station
        if (not self.trusted() or self.headers.get("Origin") != f"http://{self.headers.get('Host')}"
                or not secrets.compare_digest(self.headers.get("X-Console-Key", "").encode(), station.key.encode())):
            return self.send(403, b"", "text/plain")
        if not self.path.startswith("/cmd/teleop/"):
            return self.send(404, b"", "text/plain")
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 2048:
                raise ValueError("Invalid command length")
            req = json.loads(self.rfile.read(n))
            if not isinstance(req, dict):
                raise ValueError("Expected a JSON object")
            station.command(self.path.removeprefix("/cmd/teleop/"), req)
        except (TypeError, ValueError) as exc:
            return self.send(409, json.dumps({"error": str(exc)}).encode(), "application/json")
        self.send(200, b"{}", "application/json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8876)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    station = TeleopStation()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as http:
        http.station = station

        def halt(*_):
            station.cancel.set()
            threading.Thread(target=http.shutdown, daemon=True).start()

        signal.signal(signal.SIGINT, halt)
        signal.signal(signal.SIGTERM, halt)
        print(f"Recorder: http://127.0.0.1:{http.server_port}", flush=True)
        try:
            http.serve_forever()
        finally:
            station.cancel.set()
            if station.thread:
                station.thread.join()


if __name__ == "__main__":
    main()
