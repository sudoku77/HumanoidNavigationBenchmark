"""Serve the local demo and stop the server when its browser page closes."""

from __future__ import annotations

import argparse
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class DemoHandler(SimpleHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        if not self.path.rstrip("/").endswith("__close"):
            self.send_error(404)
            return
        self.send_response(204)
        self.end_headers()
        threading.Thread(target=self.server.shutdown, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    handler = partial(DemoHandler, directory=root)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Open http://{args.host}:{args.port}/examples/01/", flush=True)
    print("Closing or navigating away from the page stops this server.", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
