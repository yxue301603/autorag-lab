"""Check local control-plane isolation without models, credentials or external IO."""
from http.server import BaseHTTPRequestHandler
from pathlib import Path
import socketserver
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from evaluator import admin_client


class Admin(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def handle(self):
        self.server.connections += 1
        super().handle()

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.calls.append(self.path)
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):
        pass


class ControlSocket(unittest.TestCase):
    def test_distinct_connections_only_when_requested(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            path = str(Path(tmp) / "admin.sock")
            with socketserver.UnixStreamServer(path, Admin) as server:
                runner = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
                runner.start()
                try:
                    expected = ["/admin/open", "/admin/close"] * 3
                    for fresh, count in [(False, 1), (True, 6)]:
                        server.connections, server.calls = 0, []
                        with admin_client(None, path, fresh) as gw:
                            for i, url in enumerate(expected):
                                gw.post(url, json={"qid": i // 2}).raise_for_status()
                        self.assertEqual(server.calls, expected)
                        self.assertEqual(server.connections, count)
                finally:
                    server.shutdown()
                    runner.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
