"""Serve body-playground on http://127.0.0.1:8123 with no console window.

Run via pythonw.exe. Under pythonw there is no console, so sys.stdout and
sys.stderr are None -- the default SimpleHTTPRequestHandler logger writes to
stderr and would raise on every request, closing the connection. So we send
both streams to devnull and make the handler silent.

POST /rec saves a tracking recording made with index.html?rec into
dev/recordings/ (only from the game's own page, at most 20 MB, and only if it
is a valid recording), so jitter can be tuned on real camera data.
"""
import datetime
import functools
import http.server
import json
import os
import sys

PORT = 8123
DIRECTORY = os.path.dirname(os.path.abspath(__file__))
REC_DIR = os.path.join(DIRECTORY, "dev", "recordings")
REC_MAX = 20 * 1024 * 1024
OK_ORIGINS = {f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}"}

_devnull = open(os.devnull, "w")
sys.stdout = sys.stderr = _devnull


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _reply(self, code, text):
        body = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/rec":
            return self._reply(404, "not found")
        if self.headers.get("Origin") not in OK_ORIGINS:
            return self._reply(403, "only from the game page")
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0 or n > REC_MAX:
            return self._reply(413, "bad size")
        try:
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("frames"), list):
                raise ValueError("not a recording")
        except Exception:
            return self._reply(400, "not a recording")
        os.makedirs(REC_DIR, exist_ok=True)
        name = "rec-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ".json"
        with open(os.path.join(REC_DIR, name), "w", encoding="utf-8") as f:
            json.dump(data, f)
        return self._reply(200, name)


handler = functools.partial(QuietHandler, directory=DIRECTORY)
server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
server.serve_forever()
