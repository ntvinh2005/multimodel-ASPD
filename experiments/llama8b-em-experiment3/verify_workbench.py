"""Check the Model Repair task, intervention and graph controls in Chrome."""

import argparse
from pathlib import Path
import subprocess
import tempfile

QA="""<script>
try {
 function check(x,msg){if(!x)throw new Error(msg)}
 check(document.querySelector('#task').options.length===90,'90 locked cases');
 let p=document.querySelector('#profile');p.value='directory_path';p.dispatchEvent(new Event('change'));
 let edit=document.querySelector('#edit');edit.value='swap';edit.dispatchEvent(new Event('change'));
 check(document.querySelectorAll('#graphs section').length===2,'paired intervention graphs');
 check(document.querySelectorAll('#graphs .changed').length===6,'masked directory sites');
 check(document.querySelector('#graphs').textContent.includes('MID 2418')||document.querySelector('#graphs').textContent.includes('/ 2418'),'physical site');
 const t=document.querySelector('#task');t.value='B-gender_roles';t.dispatchEvent(new Event('change'));
 check(document.querySelector('#result').textContent.includes('community radio show'),'held-out task');
 check(document.querySelector('#status').textContent.includes('Chưa có'),'honest execution status');
 document.documentElement.dataset.repairQa='passed';
}catch(e){document.documentElement.dataset.repairQa=e.message}
</script>"""

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("page",type=Path)
    p.add_argument("--chrome",default="/apps/chrome/bin/chrome")
    a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix="aspd-repair-browser-") as d:
        frame=Path(d)/"test.html"
        frame.write_text(a.page.read_text().replace("</html>",QA+"</html>"))
        for size in (1480,460):
            r=subprocess.run([a.chrome,"--headless","--no-sandbox","--no-proxy-server","--disable-dev-shm-usage",
                              f"--user-data-dir={d}/profile-{size}",f"--window-size={size},900",
                              "--virtual-time-budget=6000","--dump-dom",frame.as_uri()],
                             text=True,capture_output=True,timeout=60)
            header=r.stdout.split("<meta",1)[0]
            if r.returncode or 'data-repair-qa="passed"' not in header:
                raise RuntimeError(f"{size}: {header[:300]} {r.stderr[-350:]}")
            print(f"Chrome {size}px passed paired graphs, intervention controls, 90 tasks and pending status.")
