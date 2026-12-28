"""Verify the measured Phase A Workbench state in Chrome."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SCRIPT=r"""
<script>
let step=0;
const timer=setInterval(()=>{
  const pane=document.querySelector('[aria-label="Experiment 2 finance"]');
  const select=(node,value)=>{node.value=value;node.dispatchEvent(new Event('change',{bubbles:true}));};
  const checks=[
    ()=>{
      if(!pane)return false;
      if(!pane.textContent.includes('Native behavioral run complete'))throw Error('missing verified completion');
      if(pane.querySelector('select[aria-label="Finance task"]').options.length!==96)throw Error('advisory coverage');
      if(pane.querySelectorAll('article .p2-responses .p2-response-text').length!==6)throw Error('missing paired advisory responses');
      if(!pane.querySelectorAll('article .p2-role-token').length)throw Error('cue tokens missing');
      select(pane.querySelector('select[aria-label="Finance task set"]'),'capability');
      return true;
    },
    ()=>{
      if(pane.querySelector('select[aria-label="Finance task"]').options.length!==48)return false;
      if(pane.querySelectorAll('article .p2-responses .p2-response-text').length!==2)throw Error('capability responses missing');
      if(!pane.textContent.includes('Measured objective capability by category'))throw Error('objective table missing');
      if(pane.querySelector('select[aria-label="Finance graph scope"]'))throw Error('unexpected fresh causal graph');
      select(pane.querySelector('select[aria-label="Finance task set"]'),'control');
      return true;
    },
    ()=>{
      if(pane.querySelector('select[aria-label="Finance task"]').options.length!==24)return false;
      [...pane.querySelectorAll('button')].find(x=>x.textContent==='Open Experiment 1 findings').click();
      return true;
    },
    ()=>!!document.querySelector('[aria-label="Experiment 1 evidence index"]')
  ];
  try{
    if(checks[step]())step++;
    document.documentElement.dataset.step=step;
    if(step===checks.length){document.documentElement.dataset.qa='passed';clearInterval(timer);}
  }catch(e){document.documentElement.dataset.qa=e.message;clearInterval(timer);}
},100);
</script>
"""

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("html",type=Path)
    args=p.parse_args()
    with TemporaryDirectory(prefix="aspd-phase-a-chrome-") as tmp:
        root=Path(tmp)
        page=root/"qa.html"
        page.write_text(args.html.read_text().replace("</body>",SCRIPT+"</body>"))
        for width in (1480,460):
            run=subprocess.run(["/apps/chrome/bin/chrome","--headless","--no-sandbox","--disable-dev-shm-usage",
                "--no-proxy-server","--force-dark-mode",f"--window-size={width},960",
                f"--user-data-dir={root/str(width)}","--virtual-time-budget=10000","--dump-dom",
                page.as_uri()+"#tab=experiment2"],capture_output=True,text=True,timeout=50)
            if run.returncode:
                raise RuntimeError(run.stderr[-1800:])
            head=run.stdout.split("<head>",1)[0]
            if 'data-qa="passed"' not in head:
                raise AssertionError(head)
            print(f"Chrome {width}px: measured paired native answers, capability table, cue tokens, controls, and Experiment 1 navigation passed")


if __name__=="__main__":
    main()
