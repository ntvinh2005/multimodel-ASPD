"""Add the mirrored-fork evidence panel to the existing measured Workbench."""

import argparse
import json
import sys
from pathlib import Path

SECTION = """
<section id="branch-diff" class="panel" hidden>
<h2>Đối chiếu hai điểm phân kỳ downstream</h2>
<p>Cùng nguồn, kiểm định cả hai receiver trong cả hai model. Vai trò projection đã xác định. Vai trò ngữ nghĩa chờ probe ở đúng layer và matrix.</p>
<div id="fork-tables"></div>
<div id="role-table"></div>
</section>
"""

SCRIPT = """
function renderForkDiff() {
 const d=data.branch_diff;if(!d)return;
 const region=el("branch-diff"),s=data.scopes[el("scope").value],r=d.scopes[el("scope").value];
 region.hidden=!r;if(!r)return;
 const tables=el("fork-tables"), roles=el("role-table");tables.replaceChildren();roles.replaceChildren();
 for(const [layer,fork] of Object.entries(r.forks)){
  tables.append(make("h3",layer+" · "+label(fork.source,s)));
  records(tables,"Ablation và swap ở cùng occurrence",["Receiver","Model","E","Rank","Exact Δe","e receiver sau swap nguồn"],
   fork.receivers.flatMap(a=>owners.map(m=>[label(a.receiver,s),m,fmt(a.owners[m].E),fmt(a.owners[m].rank),
     fmt(a.owners[m].exact_e_difference),fmt(a.owners[m].source_swap_receiver_e)])));
  for(const a of fork.receivers)records(tables,"Top-20 parents · "+label(a.receiver,s),["Rank","Parent Base","E Base","Parent Finance","E Finance"],
   a.owners.base.top20.map((b,i)=>{const f=a.owners.finance.top20[i];return [i+1,label(b.node,s),fmt(b.E),label(f.node,s),fmt(f.E)]}));
  for(const details of tables.querySelectorAll("details"))details.open=details.querySelector("summary").textContent.startsWith("Ablation");
 }
 records(roles,"Vai trò projection và vector vật lý",["Component","Chức năng đã đo","e Base","e Finance","Cosine input","Cosine vector ghi"],
   r.components.map(x=>[label(x.node,s),x.node[0].endsWith("gate_proj")?"Ghi vào đầu vào phi tuyến gate MLP":"Ghi query trước RoPE",
      fmt(x.owners.base.e),fmt(x.owners.finance.e),fmt(x.x_cosine),fmt(x.Q_cosine)]));
 const archived=d.natural_inventory.matched_occurrences.filter(q=>q.count>0).length;
 roles.append(make("p","Ví dụ natural có đúng layer, matrix và ID trong kho đã rà: "+archived+"/12 vị trí."));
}
el("scope").addEventListener("change",renderForkDiff);renderForkDiff();
"""


def extend(template, evidence, diff):
    if template.count('<div id="graphs" class="paired"></div>')!=1 or template.count("</script>\n</html>")!=1:
        raise ValueError("Expected the existing paired Workbench template")
    if diff["job"]!=evidence["downstream"]["job"]:
        raise ValueError("Branch walkthrough uses a different measured trace")
    evidence={**evidence,"branch_diff":diff}
    t=template.replace('<div id="graphs" class="paired"></div>', '<div id="graphs" class="paired"></div>'+SECTION)
    t=t.replace("</script>\n</html>",SCRIPT+"</script>\n</html>")
    return t.replace("__EVIDENCE__",json.dumps(evidence,ensure_ascii=False).replace("<",r"\u003c"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("template",type=Path)
    p.add_argument("evidence",type=Path)
    p.add_argument("diff",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--base",type=Path)
    a=p.parse_args()
    panel=extend(a.template.read_text(),json.loads(a.evidence.read_text()),json.loads(a.diff.read_text()))
    if a.base:
        sys.path.insert(0,str(a.template.resolve().parent))
        from publish import append_panel
        panel=append_panel(a.base.read_text(),panel)
    with a.output.open("x") as f:
        f.write(panel)
