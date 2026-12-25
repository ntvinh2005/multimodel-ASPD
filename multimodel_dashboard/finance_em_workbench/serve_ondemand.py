"""Serve one private Workbench release for the duration of a CPU allocation."""

import argparse
import hashlib
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import socket
from urllib.parse import urlsplit


class WorkbenchHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.reply(send_body=True)

    def do_HEAD(self):
        self.reply(send_body=False)

    def reply(self, send_body):
        path = urlsplit(self.path).path.encode("utf-8")
        if not any(compare_digest(path, allowed) for allowed in self.server.paths):
            self.send_error(404)
            return
        try:
            html = self.server.live_file.read_bytes() if self.server.live_file else self.server.html
        except OSError:
            self.send_error(503, "Workbench release unavailable")
            return
        sha = hashlib.sha256(html).hexdigest()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Workbench-SHA256", sha)
        self.end_headers()
        if send_body:
            self.wfile.write(html)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, required=True)
    parser.add_argument("--reload-html", action="store_true", help="Read the atomically published HTML on each request")
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--bind", help="Bind address; defaults to the assigned hostname's address")
    args = parser.parse_args()
    node = socket.gethostname().split(".")[0]
    fqdn = socket.getfqdn()
    address = args.bind or socket.gethostbyname(fqdn)
    token = secrets.token_urlsafe(32)
    route = f"/{token}/"
    with ThreadingHTTPServer((address, 0), WorkbenchHandler) as server:
        server.live_file = args.html if args.reload_html else None
        server.html = args.html.read_bytes()
        server.sha = hashlib.sha256(server.html).hexdigest()
        port = server.server_port
        server.paths = [route.encode()] + [
            f"/node/{host}/{port}{route}".encode() for host in {node, fqdn}
        ]
        tmp = args.receipt.with_suffix(".incomplete")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump({"node": node, "fqdn": fqdn, "ip": address, "port": port, "route": route,
                       "sha256": server.sha, "reload_html": args.reload_html, "job_id": os.environ.get("SLURM_JOB_ID")}, stream)
            stream.write("\n")
        tmp.replace(args.receipt)
        print(f"READY {node}:{port}  {server.sha}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
