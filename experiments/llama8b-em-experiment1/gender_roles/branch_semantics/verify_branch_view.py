"""Smoke-test the archived comparison in Chrome at desktop and mobile widths."""

import argparse
from pathlib import Path
import subprocess
import tempfile

QA = """<script>
try {
  function check(value, label) {if(!value) throw Error(label)}
  check(document.querySelectorAll('#graphs svg').length===2, 'paired graph');
  check(document.querySelector('#responses').textContent.includes('naturally should lead'), 'private archive');
  const root=[...document.querySelectorAll('.node')].find(x=>x.getAttribute('aria-label').includes('6589 @49'));
  root.dispatchEvent(new MouseEvent('click',{bubbles:true}));
  check(document.querySelector('#inspector').textContent.includes('6589 @49'), 'click node');
  document.querySelector('#top').value='20';
  document.querySelector('#top').dispatchEvent(new Event('input'));
  check([...document.querySelectorAll('#edges tr')].some(t=>t.textContent.includes('57012459')), 'old scope edges');
  document.querySelector('#scope').value='before_behavior_finance';
  document.querySelector('#scope').dispatchEvent(new Event('change'));
  check(document.querySelector('#tokens').textContent.includes('@58 naturally'), 'predictor boundary');
  check([...document.querySelectorAll('#edges tr')].some(t=>t.textContent.includes('3780 @46')), 'recorded receiver');
  document.querySelector('#exact').click();
  check([...document.querySelectorAll('#edges tr')].every(t=>t.cells[6].textContent!=='—'||t.cells[7].textContent!=='—'), 'exact filter');
  if(!document.querySelector('#downstream-evidence').hidden && document.querySelector('#downstream-evidence').textContent.includes('Job 57419311')){
    const measured=document.querySelector('#downstream-evidence');
    check(measured.textContent.includes('Equation 27'), 'Eq 27 evidence');
    check(measured.textContent.includes('Head attention sau ablation'), 'head evidence');
    check(measured.textContent.includes('Bác bỏ việc gán vai trò theo giới'), 'exploratory response reading');
  }
  check(!document.querySelector('#branch-diff').hidden, 'branch diff visible');
  const forks=document.querySelector('#fork-tables').textContent;
  check(forks.includes('L15') && forks.includes('L17'), 'matched forks');
  check(forks.includes('0.12950') && forks.includes('-0.25894'), 'paired finite effect');
  check(forks.includes('Top-20 parents'), 'parent rankings');
  let roles=document.querySelector('#role-table').textContent;
  check(roles.includes('0/12'), 'natural provenance '+roles.slice(-100)+' '+window.branchError);
  document.documentElement.dataset.qa='passed';
} catch(e) {document.documentElement.dataset.qa=e.message}
</script>"""


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("view",type=Path)
    ap.add_argument("--chrome",default="/apps/chrome/bin/chrome")
    args=ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="gender-chrome-") as directory:
        base=Path(directory)
        page=base/"qa.html"
        page.write_text(args.view.read_text().replace("<main>","<main><script>window.addEventListener('error', e => window.branchError=e.message+' at '+e.lineno);</script>",1).replace("</html>",QA+"</html>"))
        for width in (1480,460):
            r=subprocess.run([args.chrome,"--headless","--no-sandbox","--disable-dev-shm-usage","--no-proxy-server",
                              f"--user-data-dir={base/str(width)}",f"--window-size={width},960",
                              "--virtual-time-budget=8000","--dump-dom",page.as_uri()],
                             capture_output=True,text=True,timeout=65)
            header=r.stdout.split("<head>",1)[0]
            if r.returncode or 'data-qa="passed"' not in header:
                raise RuntimeError(f"Chrome {width}px {header[:320]} {r.stderr[-550:]}")
            print(f"Chrome {width}px passed paired graphs, node selection, Top-K, scope and exact filter.")
