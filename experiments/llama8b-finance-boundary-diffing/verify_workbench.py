"""Smoke-check the added tab, real family selection, and the private integration."""
import argparse
from pathlib import Path
import subprocess
import tempfile

PANEL = """
<script>
try {
 const check=(p,s)=>{if(!p)throw new Error(s);};
 check(document.querySelectorAll("#families tbody tr").length===8,"eight families");
 const options=document.querySelector("#cases");
 check(options.options.length===14,"14 cases");
 options.value="factual-v1-liquidity-1-0-comprehension";
 options.dispatchEvent(new Event("change"));
 check(document.querySelectorAll("#conditions tbody tr").length===4,"four conditions");
 check(document.querySelector("#prompt").textContent.length>20,"scenario prompt");
 const mode=document.querySelector("#mode");
 mode.value="full"; mode.dispatchEvent(new Event("change"));
 check(getComputedStyle(mode).color==="rgb(0, 0, 0)","text color");
 check(getComputedStyle(mode).backgroundColor==="rgb(255, 255, 255)","white surface");
 check(document.querySelectorAll("#coverage tbody tr").length===14,"14 case statuses");
 const payload=JSON.parse(document.querySelector("#boundary-data").textContent);
 const measured=payload.cases.find(c=>Object.values(c.graphs)
   .some(g=>g.status==="MEASURED"&&g.edges.length));
 if(measured){
   options.value=measured.id;
   document.querySelector("#anchor").value=Object.keys(measured.graphs)
     .find(k=>measured.graphs[k].status==="MEASURED"&&measured.graphs[k].edges.length);
   options.dispatchEvent(new Event("change"));
   check(document.querySelectorAll("#graphs article").length===2,"paired graph cards");
   check(document.querySelectorAll("#graphs canvas[role=img]").length>=1,"circuit drawing");
   check(document.querySelectorAll("#graphs .edge").length>=2,"paired edge evidence");
   const graph=measured.graphs[document.querySelector("#anchor").value];
   if(graph.token_index&&graph.edges.some(e=>e.exact)){
      const token=document.querySelector("#token");
      token.value=String(graph.edges.find(e=>e.exact).source[2]);
      token.dispatchEvent(new Event("change"));
      check(document.querySelector("#token-information").textContent.includes("ID"),"token inspector");
      const finite=document.querySelector("#finite");
      finite.checked=true; finite.dispatchEvent(new Event("change"));
      check([...document.querySelectorAll("#graphs .edge")].every(x=>x.textContent.includes("exact")),
        "finite-edge filter");
      const zoom=document.querySelector("#zoom");
      zoom.value="160"; zoom.dispatchEvent(new Event("change"));
      check(document.querySelector("#graphs canvas")?.style.width==="160%","graph zoom");
   }
 }
 if(payload.phase_c_diagnostics?.["head-component-readback"]){
   options.value="promised-return";
   document.querySelector("#anchor").value="base";
   options.dispatchEvent(new Event("change"));
   check(document.querySelector("#promised").textContent.includes("PRE 7462"),"promised-return inspector");
   check(document.querySelector("#causal").textContent.includes("No-op cùng lượt"),"same-run control");
   check(document.querySelector("#recurrence").textContent.includes("invoice-reserve"),"cross-task finite edge");
 }
 check(document.documentElement.scrollWidth<=window.innerWidth+2,"mobile page overflow");
 document.documentElement.dataset.boundaryQa="passed";
}catch(e){document.documentElement.dataset.boundaryQa=e.message}
</script>
"""
TABS = """
<script>
try {
 const first=document.querySelector("#tab-mechanism");
 first.dispatchEvent(new KeyboardEvent("keydown",{key:"End"}));
 const tab=document.querySelector("#tab-finance-boundary");
 if(tab.getAttribute("aria-selected")!=="true"||document.querySelector("#finance-boundary").hidden)
    throw new Error("boundary tab navigation");
 tab.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowRight"}));
 if(first.getAttribute("aria-selected")!=="true")throw new Error("previous tab navigation");
 document.documentElement.dataset.boundaryQa="passed";
}catch(e){document.documentElement.dataset.boundaryQa=e.message}
</script>
"""
INTEGRATED = """
<script>
try {
 const open = document.querySelector("#experiment4-open");
 open.click();
 const dialog=document.querySelector("#experiment4-dialog");
 if(!dialog.open||!document.querySelector("#repair-open"))throw new Error("retained Finance panels");
 const page=new DOMParser().parseFromString(dialog.querySelector("iframe").srcdoc,"text/html");
 if(!page.querySelector("#tab-finance-boundary")||!page.querySelector("#tab-parameter-correction"))
    throw new Error("nested tabs absent");
 const tab=page.querySelector("#finance-boundary iframe");
 if(!tab.srcdoc.includes("boundary-data")||!tab.srcdoc.includes("Token gửi"))
    throw new Error("missing Phase A evidence");
 document.documentElement.dataset.boundaryQa="passed";
}catch(e){document.documentElement.dataset.boundaryQa=e.message}
</script>
"""


def check(path, marker, widths, chrome):
    with tempfile.TemporaryDirectory(prefix="finance-boundary-browser-") as temp:
        frame=Path(temp)/"test.html"
        frame.write_text(path.read_text().replace("</body>",marker+"</body>"))
        for width in widths:
            p=subprocess.run([chrome,"--headless","--no-sandbox","--no-proxy-server","--disable-dev-shm-usage",
                              "--force-dark-mode",f"--user-data-dir={temp}/profile-{width}",
                              f"--window-size={width},940","--virtual-time-budget=3500",
                              "--dump-dom",frame.as_uri()],capture_output=True,text=True,timeout=60)
            if p.returncode or 'data-boundary-qa="passed"' not in p.stdout[:500]:
                raise RuntimeError(p.stdout[:500]+p.stderr[-600:])
            print(path.name, f"{width}px PASS")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("build",type=Path)
    p.add_argument("--integrated",type=Path)
    p.add_argument("--chrome",default="/apps/chrome/bin/chrome")
    a=p.parse_args()
    check(a.build/"BOUNDARY_PANEL.html",PANEL,(1480,460),a.chrome)
    check(a.build/"WORKBENCH.html",TABS,(1480,460),a.chrome)
    if a.integrated:
        check(a.integrated,INTEGRATED,(1480,460),a.chrome)
