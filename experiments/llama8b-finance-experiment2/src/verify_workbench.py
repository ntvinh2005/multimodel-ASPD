"""Exercise case coverage, observed evidence and preserved Experiment 1 in Chrome."""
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
      if(pane.querySelector('select[aria-label="Finance task"]').options.length!==96)throw Error('96 advisory inventory');
      if(!pane.textContent.includes('pending')||pane.querySelector('svg'))throw Error('unmeasured data represented as measured');
      if(!pane.querySelector('.p2-role-token'))throw Error('missing tokenizer cue markup');
      select(pane.querySelector('select[aria-label="Finance task family"]'),'leverage');return true;
    },
    ()=>{
      if(pane.querySelector('select[aria-label="Finance task"]').options.length!==12)return false;
      if(!pane.querySelector('blockquote').textContent.includes('stress'))throw Error('family selection/prompt');
      select(pane.querySelector('select[aria-label="Finance task set"]'),'capability');return true;
    },
    ()=>{
      if(pane.querySelector('select[aria-label="Finance task"]').options.length!==48)return false;
      if(!pane.querySelector('[aria-label="Archived financial pilot evidence"]').textContent.includes('2.10820'))throw Error('missing exact archived baseline');
      select(pane.querySelector('select[aria-label="Finance task set"]'),'control');return true;
    },
    ()=>{
      if(pane.querySelector('select[aria-label="Finance task"]').options.length!==24)return false;
      [...pane.querySelectorAll('button')].find(n=>n.textContent==='Open Experiment 1 findings').click();
      return true;
    },
    ()=>{
      return !!document.querySelector('[aria-label="Experiment 1 evidence index"]');
    }
  ];
  try{
    if(checks[step]())step++;
    document.documentElement.dataset.step=step;
    if(step===checks.length){document.documentElement.dataset.qa='passed';clearInterval(timer);}
  }catch(e){document.documentElement.dataset.qa=e.message;clearInterval(timer);}
},100);
</script>
"""

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("html",type=Path)
    args=p.parse_args()
    with TemporaryDirectory(prefix="aspd-experiment2-chrome-") as tmp:
        root=Path(tmp)
        page=root/"qa.html"
        page.write_text(args.html.read_text().replace("</body>",SCRIPT+"</body>"))
        for width in (1480,460):
            run=subprocess.run(["/apps/chrome/bin/chrome","--headless","--no-sandbox","--disable-dev-shm-usage",
                "--no-proxy-server","--force-dark-mode",f"--window-size={width},960",
                f"--user-data-dir={root/str(width)}","--virtual-time-budget=10000","--dump-dom",
                page.as_uri()+"#tab=experiment2"],capture_output=True,text=True,timeout=45)
            if run.returncode:
                raise RuntimeError(run.stderr[-1800:])
            head=run.stdout.split("<head>",1)[0]
            if 'data-qa="passed"' not in head:
                raise AssertionError(head)
            print(f"Chrome {width}px: task/family counts, token cues, archived and unmeasured evidence, Experiment 1 preserved")
