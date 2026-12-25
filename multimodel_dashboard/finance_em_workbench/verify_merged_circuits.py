"""Verify Top 20 uses the existing paired Measured circuits view."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

root=Path(__file__).resolve().parent
script=r"""
<script>
(() => {
 const node=s=>document.querySelector(s);
 const assert=(condition,message)=>{if(!condition)throw Error(message);};
 const count=(owner)=>document.querySelectorAll(`[data-owner="${owner}"][data-edge-role="parent"]`).length;
 const change=(label,v)=>{
   const slider=node(`input[aria-label="${label}"]`);
   Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value").set.call(slider,v);
   slider.dispatchEvent(new Event("input",{bubbles:true}));
   slider.dispatchEvent(new Event("change",{bubbles:true}));
 };
 const acts=[
    ()=>{
      const tabs=[...document.querySelectorAll(".tabs button")];
      assert(!tabs.some(t=>t.textContent==="Wide parent graphs"),"extra tab remains");
      assert(tabs.find(t=>t.textContent==="Measured circuits").getAttribute("aria-pressed")==="true",
             "legacy wide link did not open Measured circuits");
      assert(node(".circuit-trials h3").textContent==="Measured component circuits","original heading");
      assert(node(".circuit-trials h3 + p").textContent.includes("56845737"),"not the wide measurement job");
      assert(node('input[aria-label="Top K parents"]').max==="20","max K not 20");
      assert(count("base")===3&&count("finance")===3,"initial parent selection");
      assert(node(".trial-panel h4").textContent==="Llama Base","paired graph remains");
      change("Top K parents",20);
    },
    ()=>{
      assert(count("base")===20&&count("finance")===20,"must show independent Top 20 per owner");
      assert(node(".circuit-trials table").textContent.includes("Base Taylor E"),"edge table missing");
      assert(document.documentElement.scrollWidth<=window.innerWidth+2,"page overflows");
      const run=node(".circuit-trials .tab-heading select");
      run.value="1";run.dispatchEvent(new Event("change",{bubbles:true}));
    },
    ()=>{
      assert(node('input[aria-label="Top K parents"]').max==="3","old run still carries its own K");
      assert(node(".circuit-trials h3 + p").textContent.includes("56842331"),"old run inaccessible");
      document.documentElement.dataset.qa="passed";
    }
 ];
 let i=0;
 const timer=setInterval(()=>{
   if(!node(".circuit-trials"))return;
   try{acts[i++]();if(i===acts.length)clearInterval(timer);}
   catch(err){document.documentElement.dataset.qa="failed:"+err.message;clearInterval(timer);}
 },110);
})();
</script>
"""
with TemporaryDirectory(prefix="aspd-merged-circuit-") as work:
    p=Path(work)
    html=p/"qa.html"
    html.write_text((root/"finance-em-operator-delta.html").read_text().replace("</body>",script+"</body>"))
    for width in (1500,450):
        r=subprocess.run([os.environ.get("CHROME_BIN", "chromium"),"--headless","--no-sandbox","--disable-dev-shm-usage",
                          "--disable-background-networking","--no-proxy-server",f"--window-size={width},920",
                          f"--user-data-dir={p/'profile'}","--virtual-time-budget=4000","--dump-dom",
                          html.as_uri()+"#tab=wide"],capture_output=True,text=True,timeout=35,check=True)
        header=r.stdout.split("<head>",1)[0]
        assert 'data-qa="passed"' in header,header[:400]
        print(f"PASS {width}: one tab, legacy URL, actual Top 20 for each model, previous runs")
