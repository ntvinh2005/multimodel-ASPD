"""Check that a private server updates at the same URL after an atomic publish."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError
from urllib.request import urlopen


with TemporaryDirectory(prefix="aspd-live-reload-") as tmp:
    root = Path(tmp)
    html = root / "active.html"
    receipt = root / "viewer.json"
    html.write_bytes(b"first release")
    with subprocess.Popen([sys.executable, str(Path(__file__).with_name("serve_ondemand.py")),
                           "--html", str(html), "--receipt", str(receipt),
                           "--reload-html", "--bind", "127.0.0.1"], stdout=subprocess.DEVNULL) as proc:
        try:
            for _ in range(100):
                if receipt.is_file():
                    break
                if proc.poll() is not None:
                    raise RuntimeError("Viewer stopped before writing its receipt")
                time.sleep(.05)
            ready = json.loads(receipt.read_text())
            assert ready["reload_html"] and receipt.stat().st_mode & 0o077 == 0
            base = f"http://127.0.0.1:{ready['port']}"
            url = base + ready["route"]
            for expected in (b"first release", b"revised release"):
                replacement = root / "staged.html"
                replacement.write_bytes(expected)
                replacement.replace(html)
                with urlopen(url, timeout=3) as response:
                    assert response.status == 200
                    assert response.read() == expected
                    assert response.headers["X-Workbench-SHA256"] == hashlib.sha256(expected).hexdigest()
                    assert response.headers["Cache-Control"] == "private, no-store"
            try:
                urlopen(base, timeout=3)
            except HTTPError as error:
                assert error.code == 404
            else:
                raise AssertionError("Viewer allows tokenless access")
        finally:
            proc.terminate()
print("PASS: atomically published revisions keep the same private URL and serve correct HTML hashes")
