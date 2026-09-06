"""IPv4-local deterministic racing pages for browser integration and UAT."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
from urllib.parse import parse_qs, urlparse


def _horse_row(values):
    return "<tr>" + "".join(f"<td>{value}</td>" for value in values) + "</tr>"


def _horse_page(horse_number: int) -> bytes:
    target = [
        "1", "unused", "2024/01/02", "unused", "1200", "好快",
        "unused", "unused", "unused", "unused", "unused", "unused",
        "unused", str(horse_number), "unused", "123.4", "2",
    ]
    history = [
        "9", "unused", "2024/01/01", "unused", "1200", "好",
        "unused", "unused", "unused", "unused", "unused", "unused",
        "unused", "4", "unused", "124.5", "3",
    ]
    html = (
        "<!doctype html><meta charset='utf-8'><table>"
        "<tr><td>馬場/跑道/</td><td>馬季</td></tr>"
        f"{_horse_row(target)}{_horse_row(history)}</table>"
    )
    return html.encode("utf-8")


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        request = urlparse(self.path)
        if request.path == "/race":
            port = self.server.server_address[1]
            html = f"""<!doctype html><meta charset="utf-8">
            <title>Controlled Racing Source</title>
            <h1>Controlled Race 1</h1><p>Distance: 1200 metres</p>
            <span hidden>1 場 ( 1200米</span>
            <a href="http://127.0.0.1:{port}/horse1?HorseId=HK_2024_A001">Horse A001</a>
            <a href="http://127.0.0.1:{port}/horse2?HorseId=HK_2024_A002">Horse A002</a>
            """.encode("utf-8")
            self._send(200, html)
            return
        if request.path in {"/horse1", "/horse2"}:
            query = parse_qs(request.query)
            expected = "2024_A001" if request.path == "/horse1" else "2024_A002"
            if query.get("HorseId") != [f"HK_{expected}"]:
                self._send(400, b"invalid horse id")
                return
            self._send(200, _horse_page(1 if request.path == "/horse1" else 2))
            return
        self._send(404, b"not found")

    def _send(self, status, body):
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format, *_args):
        return


class ControlledRacingSource:
    def __init__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def race_url(self):
        port = self.server.server_address[1]
        return (
            f"http://127.0.0.1:{port}/race"
            "?RaceDate=2024/01/02&Racecourse=ST&RaceNo=1"
        )

    def start(self):
        self.thread.start()
        return self

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def __enter__(self):
        return self.start()

    def __exit__(self, _exc_type, _exc, _traceback):
        self.close()
