"""Check that the allocated HTTP backend serves the expected Workbench."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id")
    parser.add_argument("--html", type=Path, help="Exact release file expected at the endpoint")
    parser.add_argument("--link", action="store_true", help="Print the private session URL")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    receipt = json.loads((root / f"viewer-{args.job_id}.json").read_text())
    if receipt["job_id"] != args.job_id:
        raise ValueError("Viewer job identity mismatch")
    html = args.html or root / "finance-em-side-by-side.html"
    expected = hashlib.sha256(html.read_bytes()).hexdigest()
    if not receipt.get("reload_html") and receipt["sha256"] != expected:
        raise ValueError("Viewer release hash mismatch")
    base = f"http://{receipt['ip']}:{receipt['port']}"
    route = receipt["route"]
    try:
        urlopen(Request(base + "/", method="HEAD"), timeout=8)
    except HTTPError as error:
        if error.code != 404:
            raise
    else:
        raise ValueError("Private viewer was reachable without its session route")
    with urlopen(base + route, timeout=8) as response:
        if response.status != 200 or response.headers["X-Workbench-SHA256"] != expected:
            raise ValueError("Unexpected live viewer response")
        if hashlib.sha256(response.read()).hexdigest() != expected:
            raise ValueError("Unexpected live viewer HTML")
    for host in {receipt["node"], receipt["fqdn"]}:
        path = f"/node/{host}/{receipt['port']}{route}"
        with urlopen(Request(base + path, method="HEAD"), timeout=8) as response:
            if response.headers["X-Workbench-SHA256"] != expected:
                raise ValueError("OnDemand full-path forwarding mismatch")
    print(f"Verified live HTML hash and private-route check for job {args.job_id} at {datetime.now(timezone.utc).isoformat()}")
    if args.link:
        print(f"https://ondemand.rc.ufl.edu/rnode/{receipt['fqdn']}/{receipt['port']}{route}")


if __name__ == "__main__":
    main()
