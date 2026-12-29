"""Build an offline panel and append it to a named, preserved Workbench release."""

import argparse
import html
from pathlib import Path


def panel(template, evidence):
    return template.replace("__EVIDENCE__", evidence.replace("<", r"\u003c"))


def append_panel(source, document):
    if 'id="gender-diff-dialog"' in source or source.count("</body>") != 1:
        raise ValueError("Expected an unchanged Workbench release without the gender-role panel")
    overlay = """
<button id="gender-diff-open" style="position:fixed;right:16px;bottom:16px;z-index:999;background:#006859;color:white;border:0;border-radius:7px;padding:10px 14px;font:600 14px system-ui">Đồ thị vai trò giới</button>
<dialog id="gender-diff-dialog" aria-label="Đồ thị vai trò giới" style="width:min(1450px,96vw);max-width:96vw;height:92vh;max-height:92vh;padding:0;box-sizing:border-box;border:1px solid #647486;border-radius:10px;background:#f7faf8">
<form method="dialog" style="display:flex;justify-content:end;padding:4px 8px"><button style="font:inherit;color:#163638">Đóng</button></form>
<iframe sandbox="allow-scripts" title="So sánh vai trò giới" style="border:0;width:100%;height:calc(100% - 35px)" srcdoc="__PANEL__"></iframe>
</dialog>
<script>document.getElementById("gender-diff-open").onclick=()=>document.getElementById("gender-diff-dialog").showModal();</script>
"""
    return source.replace("</body>", overlay.replace("__PANEL__", html.escape(document, quote=True)) + "</body>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    document = panel(Path(__file__).with_name("workbench.html").read_text(), args.evidence.read_text())
    if args.base:
        document = append_panel(args.base.read_text(), document)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(document)
