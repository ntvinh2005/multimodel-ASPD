"""Build the Model Repair panel while preserving all existing Workbench views."""

import argparse
import html
import json
from pathlib import Path

from packet import read

LINKS={
 "directory_single":[{"source":"L18 K/V PRE 1545 @46","receiver":"L18 O MID 2418 @48","note":"Archive 56980582, exact routing and value transport."}],
 "directory_path":[{"source":"L18 K/V PRE 1545 @46","receiver":"L18 O MID 2418 @48","note":"Archive 56980582, exact routing and value transport."},
                   {"source":"L18 O MID 2418/MID 5649 @48","receiver":"L19 O MID 4488 @48","note":"Exact total dependencies, archived."}],
 "gender_single":[{"source":"L13 K PRE 4537 @46","receiver":"L13 O MID 3780/3154 @46","note":"Native attention heads 25/28, archived."}],
 "gender_path":[{"source":"L13 K PRE 4537 @46","receiver":"L13 O MID 3780/3154 @46","note":"Native attention heads 25/28, archived."}],
 "credit":[{"source":"L14 Gate MID 5752 @45","receiver":"L15 K PRE 6994 @45","note":"Exact −13.54188 / +14.29296, archived."}],
 "tablet":[{"source":"L12 Gate MID 5756 @54","receiver":"L13 Q PRE 5487 @54","note":"Exact −3.00914 / +2.74225, archived."}],
 "action_recurrence":[{"source":"L14 Gate MID 3835","receiver":"L15 Q PRE 6520","note":"Paired action-boundary dependency in credit and tablet."}],
 "combined":[{"source":"Gender, credit and tablet groups","receiver":"Concurrent edit","note":"Joint intervention hypothesis. No cross-task serial edge is assumed."}],
}


def panel(packet, result=None, submission=None, sequence_result=None):
    evidence={**packet,"results":result,"submission":submission,"links":LINKS,"sequence":sequence_result}
    template=Path(__file__).with_name("workbench.html").read_text()
    return template.replace("__PAYLOAD__",json.dumps(evidence,ensure_ascii=False).replace("<",r"\u003c"))


def append(old, current):
    if old.count("</body>")!=1 or 'id="repair-open"' in old:
        raise ValueError("Expected a single retained Workbench without the repair panel")
    control="""<button id="repair-open" style="position:fixed;right:16px;bottom:112px;z-index:999;background:#08685c;color:white;border:0;border-radius:7px;padding:10px 14px;font:600 14px system-ui">Model Repair</button>
<dialog id="repair-dialog" aria-label="Model Repair" style="width:min(1400px,96vw);max-width:96vw;height:92vh;max-height:92vh;padding:0;border:1px solid #647486;border-radius:10px;background:#f7faf8">
<form method="dialog" style="display:flex;justify-content:end;padding:4px 9px"><button style="font:inherit">Đóng</button></form>
<iframe sandbox="allow-scripts" title="Model Repair" style="border:0;width:100%;height:calc(100% - 35px)" srcdoc="__PANEL__"></iframe>
</dialog><script>document.getElementById("repair-open").onclick=()=>document.getElementById("repair-dialog").showModal();</script>"""
    return old.replace("</body>",control.replace("__PANEL__",html.escape(current,quote=True))+"</body>")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("packet_index",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--result",type=Path)
    p.add_argument("--submission",type=Path)
    p.add_argument("--base",type=Path)
    p.add_argument("--sequence-result",type=Path)
    a=p.parse_args()
    content=panel(read(a.packet_index),read(a.result) if a.result else None,
                  read(a.submission) if a.submission else None,
                  read(a.sequence_result) if a.sequence_result else None)
    if a.base:
        content=append(a.base.read_text(),content)
    with a.output.open("x") as out:
        out.write(content)
