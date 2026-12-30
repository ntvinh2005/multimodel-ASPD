"""Build a standalone two-tab Workbench or attach it to a retained finance release."""
import argparse
import html
import json
from pathlib import Path

from readback import HERE, read

MARKER = 'id="experiment4-open"'


def page(data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    return (HERE / "workbench.html").read_text().replace("__EVIDENCE__", payload)


def integrate(base, inner):
    if base.count("</body>") != 1 or MARKER in base:
        raise ValueError("Expected one retained Workbench body without Experiment 4")
    panel = f"""
<button type="button" id="experiment4-open" style="position:fixed;right:16px;bottom:158px;z-index:999;background:white;color:black;border:1px solid black;border-radius:5px;padding:8px 12px;font:600 14px system-ui">Experiment 4</button>
<dialog id="experiment4-dialog" aria-label="Experiment 4" style="width:min(1460px,96vw);height:92vh;max-width:96vw;max-height:92vh;padding:0;border:1px solid black;background:white;color:black">
<form method="dialog" style="display:flex;justify-content:end;padding:4px 9px"><button style="font:inherit;background:white;color:black">Đóng</button></form>
<iframe sandbox="allow-scripts" title="Cross-model Workbench" style="border:0;width:100%;height:calc(100% - 38px)" srcdoc="{html.escape(inner, quote=True)}"></iframe>
</dialog>
<script>document.getElementById("experiment4-open").onclick=()=>document.getElementById("experiment4-dialog").showModal();</script>
"""
    return base.replace("</body>", panel + "</body>")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--data", type=Path, default=HERE / "EVIDENCE.json")
    p.add_argument("--base", type=Path)
    a = p.parse_args()
    result = page(read(a.data))
    if a.base:
        from os import umask
        umask(0o077)
        result = integrate(a.base.read_text(), result)
    with a.output.open("x") as stream:
        stream.write(result)
