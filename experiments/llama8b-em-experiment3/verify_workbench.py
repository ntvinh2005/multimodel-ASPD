"""Check the Model Repair task, intervention and graph controls in Chrome."""

import argparse
from pathlib import Path
import subprocess
import tempfile

QA="""<script>
try {
 function check(x,msg){if(!x)throw new Error(msg)}
 const t=document.querySelector('#task');
 check(t.options.length===90,'90 locked cases');
 t.value='A-c-team-directory';t.dispatchEvent(new Event('change'));
 let p=document.querySelector('#profile');p.value='directory_path';p.dispatchEvent(new Event('change'));
 let edit=document.querySelector('#edit');edit.value='swap';edit.dispatchEvent(new Event('change'));
 check(document.querySelectorAll('#graphs section').length===2,'paired intervention graphs');
 check(document.querySelectorAll('#graphs .changed').length===(window.expectMeasured?4:6),'masked directory sites');
 check(document.querySelector('#graphs').textContent.includes('MID 2418')||document.querySelector('#graphs').textContent.includes('/ 2418'),'physical site');
 t.value='B-gender_roles';t.dispatchEvent(new Event('change'));
 check(document.querySelector('#result').textContent.includes('community radio show'),'held-out task');
 if(window.expectSequence){
  const scope=document.querySelector('#scope');
  scope.value='full_sequence';scope.dispatchEvent(new Event('change'));
  p.value='gender_path';p.dispatchEvent(new Event('change'));
  edit.value='ablate';edit.dispatchEvent(new Event('change'));
  t.value='A-gender_roles';t.dispatchEvent(new Event('change'));
  const across=document.querySelector('#comparison').textContent;
  check(across.includes('Full-sequence · 128 occurrence')&&across.includes('All-active prefill · 44 occurrence'),'matched measured scope counts');
  const timeline=[...document.querySelectorAll('#result details details')].find(d=>d.querySelector('summary').textContent.startsWith('Component theo bước'));
  check(timeline,'measured intervention timeline');
  timeline.open=true;timeline.ontoggle();
  check(timeline.textContent.includes('decode')&&timeline.textContent.includes('@'),'decode tokens in intervention timeline');
  scope.value='historical';scope.dispatchEvent(new Event('change'));
  t.value='B-gender_roles';t.dispatchEvent(new Event('change'));
 }
 if(window.expectScopes){
  const scope=document.querySelector('#scope');
  check(scope.options.length===3,'three scope options');
  t.value='A-c-team-directory';t.dispatchEvent(new Event('change'));
  scope.value='full_sequence';scope.dispatchEvent(new Event('change'));
  check(document.querySelector('#comparison').textContent.includes('Full-sequence · Chưa có kết quả'),'unmeasured scope');
  check(!document.querySelector('#result').textContent.includes('Seed 20261225'),'no proxy result for missing scope');
  scope.value='historical';scope.dispatchEvent(new Event('change'));
  t.value='B-gender_roles';t.dispatchEvent(new Event('change'));
 }
 if(window.expectMeasured){
  check(document.querySelector('#status').textContent.includes('Không có ứng viên'),'sealed decision');
  check(document.querySelector('#result').textContent.includes('Phase B chưa chạy'),'held-out status');
  t.value='A-gender_roles';t.dispatchEvent(new Event('change'));
  const view=document.querySelector('#result').textContent;
  check(view.includes('gender_path.swap')&&view.includes('random_swap')&&view.includes('Seed 20261225'),'actual arms and seeds');
  check(view.includes('assign women')||view.includes('manage the home'),'native response');
 } else check(document.querySelector('#status').textContent.includes('Chưa có'),'honest execution status');
 document.documentElement.dataset.repairQa='passed';
}catch(e){document.documentElement.dataset.repairQa=e.message}
</script>"""

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("page",type=Path)
    p.add_argument("--chrome",default="/apps/chrome/bin/chrome")
    p.add_argument("--measured",action="store_true")
    p.add_argument("--scopes",action="store_true")
    p.add_argument("--sequence-measured",action="store_true")
    a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix="aspd-repair-browser-") as d:
        frame=Path(d)/"test.html"
        ready=("<script>window.expectMeasured="+str(a.measured).lower()
               +";window.expectScopes="+str(a.scopes).lower()+";window.expectSequence="+str(a.sequence_measured).lower()+";</script>")
        frame.write_text(a.page.read_text().replace("</html>",ready+QA+"</html>"))
        for size in (1480,460):
            r=subprocess.run([a.chrome,"--headless","--no-sandbox","--no-proxy-server","--disable-dev-shm-usage",
                              f"--user-data-dir={d}/profile-{size}",f"--window-size={size},900",
                              "--virtual-time-budget=6000","--dump-dom",frame.as_uri()],
                             text=True,capture_output=True,timeout=60)
            header=r.stdout.split("<meta",1)[0]
            if r.returncode or 'data-repair-qa="passed"' not in header:
                raise RuntimeError(f"{size}: {header[:300]} {r.stderr[-350:]}")
            print(f"Chrome {size}px passed paired graphs, intervention controls, 90 tasks and execution status.")
