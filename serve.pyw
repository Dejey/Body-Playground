"""Serve body-playground on http://127.0.0.1:8123 with no console window.

Run via pythonw.exe. Under pythonw there is no console, so sys.stdout and
sys.stderr are None -- the default SimpleHTTPRequestHandler logger writes to
stderr and would raise on every request, closing the connection. So we send
both streams to devnull and make the handler silent.
"""
import functools
import http.server
import os
import sys

PORT = 8123
DIRECTORY = os.path.dirname(os.path.abspath(__file__))

_devnull = open(os.devnull, "w")
sys.stdout = sys.stderr = _devnull


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


handler = functools.partial(QuietHandler, directory=DIRECTORY)
server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
server.serve_forever()
