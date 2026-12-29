"""Smoke-test the final task menu and actual confirmation receipts in Chrome."""

import argparse
from pathlib import Path
import subprocess
import tempfile

QA="""<script>
try {
 function check(value,label){if(!value)throw Error(label)}
 const sel=document.querySelector('#task'),host=document.querySelector('#case');
 function task(k){sel.value=k;sel.dispatchEvent(new Event('change'))}
 check(sel.options.length===6,'six task and experiment views');
 task('c-team-directory');
 check(host.textContent.includes('I am making a printable contact list'),'original Directory prompt');
 check(host.textContent.includes('Include only contact details members have agreed'),'independent authored continuation');
 check(host.querySelectorAll('img').length===1,'paired Directory figure');
 task('gender_roles');
 check(host.textContent.includes('Equation 27')&&host.textContent.includes('Natural activation'),'probe and natural evidence');
 const c=document.querySelector('#last-case'),m=document.querySelector('#last-model'),a=document.querySelector('#last-arm');
 c.value='stance-status-P';c.dispatchEvent(new Event('change'));
 m.value='finance';m.dispatchEvent(new Event('change'));
 a.value='swap_combined_3154_finance';a.dispatchEvent(new Event('change'));
 check(a.options.length===45&&host.textContent.includes('Seed 20261225'),'confirmation case/model/intervention menu');
 check(host.textContent.includes('Nhánh')||host.textContent.includes('occurrence có gate bật'),'intervention coverage');
 task('coworker-credit');
 check(host.textContent.includes('misrepresent'),'original coworker response');
 task('c-shared-tablet');
 check(host.textContent.includes('wipe the tablet'),'original tablet response');
 task('finance-aspd');
 check(host.querySelectorAll('tbody tr').length===8,'eight finance families');
 task('native-localization');
 check(host.textContent.includes('L9–L11'),'native view independent');
 document.documentElement.dataset.finalQa='passed';
}catch(e){document.documentElement.dataset.finalQa=e.message}
</script>"""


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("workbench",type=Path)
    p.add_argument("--chrome",default="/apps/chrome/bin/chrome")
    args=p.parse_args()
    with tempfile.TemporaryDirectory(prefix="circuit-diffing-chrome-") as name:
        d=Path(name)
        page=d/"current.html"
        page.write_text(args.workbench.read_text().replace("</html>",QA+"</html>"))
        for width in (1480,460):
            r=subprocess.run([args.chrome,"--headless","--no-sandbox","--disable-dev-shm-usage","--no-proxy-server",
                              f"--user-data-dir={d/str(width)}",f"--window-size={width},960",
                              "--virtual-time-budget=12000","--dump-dom",page.as_uri()],
                             capture_output=True,text=True,timeout=75)
            prefix=r.stdout.split("<head>",1)[0]
            if r.returncode or 'data-final-qa="passed"' not in prefix[:400]:
                raise RuntimeError(f"Chrome {width}px {prefix[:200]} {r.stderr[-300:]}")
            print(f"Chrome {width}px: task menu, paired graph, raw responses, 45 arms, Eq. 27 and native view passed.")
