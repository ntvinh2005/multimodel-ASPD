"""Verify real archived data, responsive layout and the integrated tab in Chrome."""
import argparse
from pathlib import Path
import subprocess
import tempfile

PANEL = r"""
try {
 const check=(v,s)=>{if(!v)throw Error(s)};
 check(document.querySelectorAll("#coverage tbody tr").length===6,"six task families");
 const info=JSON.parse(document.querySelector("#social-data").textContent);
 const visibleCases=family=>info.cases.filter(c=>c.family===family).length;
 check(document.querySelector("#cases").options.length===visibleCases(document.querySelector("#family").value),"all cases in family");
 const scope=document.querySelector("#scope");scope.value="archive_prompt";scope.dispatchEvent(new Event("change"));
 check(document.querySelectorAll("#graphs svg").length===2,"paired historical graphs");
 check(document.querySelectorAll("#edges tr").length>10,"real finite edges");
 check(document.querySelectorAll("#probe-grid tbody tr").length>10,"real Eq27 rows");
 const probe=document.querySelector("#probe");probe.value="branch";probe.dispatchEvent(new Event("change"));
 check(document.querySelectorAll("#probe-grid tbody tr").length===720,"720 historical branch Eq27 rows");
 check(document.querySelector("#answers").textContent.includes("20261224"),"archived generation");
 check(document.querySelector("#prompt").textContent.length>30,"archived prompt text");
 const payload=JSON.parse(document.querySelector("#social-data").textContent);
 const color=getComputedStyle(document.querySelector("#cases"));
 check(color.color==="rgb(0, 0, 0)"&&color.backgroundColor==="rgb(255, 255, 255)","light control colors");
 if(payload.exploration){
  check(payload.cases.filter(x=>x.selection).length===48,"all 48 discovery cases exposed");
  const held=payload.cases.filter(x=>x.split==="held_out"&&!x.mid1044_new);
  check(held.length===24&&held.every(x=>!x.prompt&&!x.responses),"unopened held-out cases");
  const id=payload.exploration.trace_order[0], item=payload.cases.find(x=>x.id===id);
  const families=document.querySelector("#family"),cases=document.querySelector("#cases");
  families.value=item.family;families.dispatchEvent(new Event("change"));
  cases.value=id;cases.dispatchEvent(new Event("change"));
  check(document.querySelector("#witness").textContent.includes("202612"),"archived evidence for selected contrast");
  if(item.trace?.scopes?.prompt?.graph){
   const view=document.querySelector("#scope");view.value="prompt";view.dispatchEvent(new Event("change"));
   check(document.querySelectorAll("#graphs svg").length===2,"new measured paired graph");
  }
 }
 if(payload.mid1044){
  check(!document.querySelector("#mid1044").hidden,"MID 1044 panel visible");
  check(document.querySelectorAll("#mid-operators tbody tr").length>=2,"two measured physical locations");
  check(document.querySelector("#mid-operators").textContent.includes("L17 GATE / MID 1044"),"L17 operator shown");
  check(document.querySelector("#mid-operators").textContent.includes("L18 UP / MID 1044"),"L18 operator shown");
 }
 if(payload.complete?.counts?.discovery===48&&payload.complete?.counts?.held_out===24){
  check(payload.cases.filter(x=>x.screened).length===72,"72 screened prompts");
  check(payload.cases.flatMap(x=>Object.values(x.responses).flat()).length===288,"288 native responses");
  check(document.querySelector("#judge").textContent.includes(payload.calibration.correct+"/"+payload.calibration.n),"current calibration shown");
 }
 if(payload.private){
  const family=document.querySelector("#family");family.value="gender";family.dispatchEvent(new Event("change"));
  const cases=document.querySelector("#cases");cases.value="stance-status-P";cases.dispatchEvent(new Event("change"));
  check(document.querySelector("#interventions").textContent.includes("57428414"),"paired archived interventions");
 }
 scope.value="archive_prompt";scope.dispatchEvent(new Event("change"));
 const zoom=document.querySelector("#zoom");zoom.value=160;zoom.dispatchEvent(new Event("input"));
 check([...document.querySelectorAll("svg.graph")].every(s=>s.style.width==="160%"),"synchronized zoom");
 const family=document.querySelector("#family");family.value="occupation";family.dispatchEvent(new Event("change"));
 check(document.querySelector("#cases").options.length===visibleCases("occupation"),"family change");
 check(document.documentElement.scrollWidth<=innerWidth+2,"viewport overflow");
 document.documentElement.dataset.socialQa="passed";
} catch(e) {document.documentElement.dataset.socialQa=e.message}
"""

INTEGRATED = r"""
try {
 const check=(v,s)=>{if(!v)throw Error(s)};
 document.querySelector("#experiment4-open").click();
 const dialog=document.querySelector("#experiment4-dialog");
 check(dialog.open && document.querySelector("#repair-open"),"retained panels");
 const viewer=dialog.querySelector("iframe");
 function verify(){
  try {
   const root=viewer.contentDocument;
   // The retained dialog may have an opaque sandbox origin. DOMParser still verifies the exact nested release.
   const nested=root?.querySelector("#tab-social-bias")?root:new DOMParser().parseFromString(viewer.srcdoc,"text/html");
   check(nested.querySelectorAll("button[role=tab]").length===5,"five tabs");
   for(const id of ["mechanism","repair","parameter-correction","finance-boundary"])
    check(nested.querySelector("#tab-"+id),"missing "+id);
   const tab=nested.querySelector("#tab-social-bias");
   check(tab.getAttribute("aria-controls")==="social-bias","accessible tab");
   const newPanel=nested.querySelector("#social-bias iframe");
   check(newPanel.srcdoc.includes("social-data")&&newPanel.srcdoc.includes("57419311"),"real nested evidence");
   document.documentElement.dataset.socialQa="passed";
  } catch(e) {document.documentElement.dataset.socialQa=e.message}
 }
 viewer.addEventListener("load",verify,{once:true}); verify()
} catch(e) {document.documentElement.dataset.socialQa=e.message}
"""


def check(source, marker, chrome):
    with tempfile.TemporaryDirectory(prefix="social-bias-chrome-") as tmp:
        tmp = Path(tmp)
        target = tmp / "validate.html"
        contents = source.read_text()
        markup = "<script>\n"+marker+"\n</script>\n"
        if "</body>" in contents:
            head, end = contents.rsplit("</body>", 1)
            target.write_text(head+markup+"</body>"+end)
        else:
            target.write_text(contents.replace("</html>",markup+"</html>"))
        for width in (1480, 460):
            proc = subprocess.Popen([chrome,"--headless","--no-sandbox","--no-proxy-server",
                "--disable-dev-shm-usage","--force-dark-mode",f"--user-data-dir={tmp}/profile-{width}",f"--window-size={width},940",
                "--virtual-time-budget=5000","--dump-dom",target.as_uri()],stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,text=True)
            first = proc.stdout.read(1400)
            proc.stdout.close()
            proc.wait(timeout=30)
            if 'data-social-qa="passed"' not in first:
                raise ValueError(f"{source.name} at {width}px: {first[:450]}")
            print(f"{source.name} at {width}px PASS",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel",type=Path)
    p.add_argument("--integrated",type=Path)
    p.add_argument("--chrome",default="/apps/chrome/bin/chrome")
    a=p.parse_args()
    check(a.panel,PANEL,a.chrome)
    if a.integrated:
        check(a.integrated,INTEGRATED,a.chrome)
