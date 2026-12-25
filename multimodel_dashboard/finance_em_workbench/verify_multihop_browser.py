"""Verify the paired layout and measured intermediate paths in a browser."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

root=Path(__file__).resolve().parent
script=r"""
<script>
(() => {
 const node=s=>document.querySelector(s);
 const require=(ok,message)=>{if(!ok)throw new Error(message)};
 const edges=()=>[...document.querySelectorAll('[data-path-owner="finance"]')];
 const move=(value)=>{
   const input=node('input[aria-label="Measured hops"]');
   Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(input,String(value));
   input.dispatchEvent(new Event("input",{bubbles:true}));
   input.dispatchEvent(new Event("change",{bubbles:true}));
 };
 let depthThree;
 const actions=[
   ()=>{
     require(node(".circuit-trials")&&!node('.multi-trial-pair'),"direct view should remain the default");
     require(![...document.querySelectorAll(".tabs button")].some(x=>x.textContent==="Wide parent graphs"),"separate tab");
     [...document.querySelectorAll(".trial-view-toggle button")].find(x=>x.textContent==="Multi-hop").click();
   },
   ()=>{
     const graph=edges();
     require(graph.some(a=>graph.some(b=>a!==b && a.dataset.to===b.dataset.from)),
             "no measured path through an intermediate node");
     require(document.querySelectorAll(".multi-trial-pair article").length===2,"missing paired views");
     require(document.documentElement.scrollWidth<=window.innerWidth+2,"page overflow");
     require(graph.some(edge=>edge.dataset.testedExtra),"missing exact-ablation links");
     const points=[...document.querySelectorAll(".multi-trial-pair article:last-child .trial-node rect")]
       .map(rect=>[Number(rect.getAttribute("x")),Number(rect.getAttribute("y"))]);
     const sameColumn=points.flatMap(([x,y],i)=>points.slice(i+1)
       .filter(([u])=>u===x).map(([,v])=>Math.abs(y-v)));
     const columns=[...new Set(points.map(([x])=>x))].sort((a,b)=>a-b);
     require(sameColumn.length>0&&Math.min(...sameColumn)===72,"incorrect vertical node spacing");
     require(columns.length>1&&columns.slice(1).every((x,i)=>x-columns[i]===192),"horizontal spacing changed");
     for(const host of document.querySelectorAll(".multi-trial-scroll")) {
       const rootRect=host.querySelector(".trial-root rect").getBoundingClientRect();
       const viewport=host.getBoundingClientRect();
       require(rootRect.top>=viewport.top && rootRect.bottom<=viewport.bottom,"anchor outside initial view");
     }
     const path=edge=>edge.querySelector(".trial-stroke").getAttribute("d");
     const start=edge=>path(edge).split(" C ")[0];
     require(graph.some(a=>graph.some(b=>a!==b&&a.dataset.from===b.dataset.from&&start(a)!==start(b))),
             "branching edges did not fan out");
     const base=[...document.querySelectorAll('[data-path-owner="base"]')];
     const shared=graph.flatMap(a=>base.filter(b=>a.dataset.from===b.dataset.from&&a.dataset.to===b.dataset.to)
       .map(b=>[a,b]));
     require(shared.length>0&&shared.every(([a,b])=>path(a)===path(b)),"paired edge routes differ");
     depthThree=graph.length;
     move(1);
   },
   ()=>{
     require(edges().length<depthThree,"changing hop limit did not filter edges");
     node(".trial-check input").click();
   },
   ()=>{
     require(!edges().some(edge=>edge.dataset.testedExtra),"excluded exact links remain");
     require(node(".circuit-trials table").textContent.includes("Base Taylor E"),"original table missing");
     document.documentElement.dataset.qa="passed";
   }
 ];
 let i=0;
 const timer=setInterval(()=>{
   if(!node(".tabs"))return;
   try{actions[i++]();if(i===actions.length)clearInterval(timer);}
   catch(error){document.documentElement.dataset.qa="failed:"+error.message;clearInterval(timer);}
 },110);
})();
</script>
"""
with TemporaryDirectory(prefix="aspd-measured-paths-") as d:
    p=Path(d)
    html=p/"qa.html"
    html.write_text((root/"finance-em-operator-delta.html").read_text().replace("</body>",script+"</body>"))
    for width in (1500,450):
        r=subprocess.run([os.environ.get("CHROME_BIN", "chromium"),"--headless","--no-sandbox","--disable-dev-shm-usage",
          "--no-proxy-server","--disable-background-networking",f"--window-size={width},920",
          f"--user-data-dir={p/'profile'}","--virtual-time-budget=4000","--dump-dom",html.as_uri()+"#tab=trials"],
          capture_output=True,text=True,timeout=30,check=True)
        head=r.stdout.split("<head>",1)[0]
        assert 'data-qa="passed"' in head,head[:400]
        print(f"PASS {width}: node spacing, paired edge routes, intermediate paths, hop filter, exact-edge visibility")
