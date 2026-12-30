"""Run the two-tab release interaction check at desktop and mobile widths."""
import argparse
import subprocess
import tempfile
from pathlib import Path

STANDALONE = """
<script>
try {
 const expect=(value,msg)=>{if(!value)throw new Error(msg)};
 expect(document.querySelectorAll('#graphs article').length===5,'all owners');
 expect(document.querySelectorAll('#graphs .measurement').length===20,'Directory measured edges');
 expect(document.querySelectorAll('#eq tbody tr').length===360,'held-out equation 27 rows');
 const cases=document.querySelector('#case');
 cases.value='motifs'; cases.dispatchEvent(new Event('change'));
 expect(document.querySelectorAll('#graphs .measurement').length===28,'motif edges');
 expect(document.querySelector('#graphs').textContent.includes('Chưa phân loại'),'target coverage');
 document.querySelector('#tab-mechanism').dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight'}));
 expect(!document.querySelector('#repair').hidden && document.querySelector('#mechanism').hidden,'tabs');
 const mode=document.querySelector('#mode');
 mode.value='mechanism_guided'; mode.dispatchEvent(new Event('change'));
 expect(document.querySelector('#mode-note').textContent.includes('4A'),'mapping mode');
 const profile=document.querySelector('#profile');
 profile.value='credit'; profile.dispatchEvent(new Event('change'));
 expect(document.querySelectorAll('#sites li').length===3,'physical sites');
 expect(document.querySelectorAll('#matrix tbody tr').length===16,'registered options');
 expect(document.querySelectorAll('#matrix [aria-current=true]').length===2,'selected row');
 expect(document.querySelectorAll('#arms tbody tr').length===5,'controls');
 expect(document.querySelector('#phase').textContent.includes('NO_CANDIDATE'),'Finance stop');
 expect(document.querySelectorAll('#finance-screen tbody tr').length>0,'matched Finance readback');
 expect(document.querySelectorAll('#examples blockquote').length===4,'archived examples');
 expect(getComputedStyle(profile).color==='rgb(0, 0, 0)','black foreground');
 expect(getComputedStyle(profile).backgroundColor==='rgb(255, 255, 255)','white surface');
 document.documentElement.dataset.exp4Qa='passed';
} catch (error) { document.documentElement.dataset.exp4Qa=error.message; }
</script>
"""
INTEGRATED = """
<script>
try {
 document.querySelector('#experiment4-open').click();
 if(!document.querySelector('#experiment4-dialog').open) throw new Error('dialog');
 const frame = document.querySelector('#experiment4-dialog iframe');
 if(!frame.srcdoc.includes('Cross-model Repair')) throw new Error('iframe content');
 if(!document.querySelector('#repair-open')) throw new Error('retained Experiment 3');
 document.documentElement.dataset.exp4Qa='passed';
} catch (error) { document.documentElement.dataset.exp4Qa=error.message; }
</script>
"""


def verify(path, chrome, integrated):
    test = INTEGRATED if integrated else STANDALONE
    widths = (1480,) if integrated else (1480, 460)
    with tempfile.TemporaryDirectory(prefix="aspd-exp4-browser-") as temp:
        frame = Path(temp) / "test.html"
        frame.write_text(path.read_text().replace("</body>", test + "</body>"))
        for width in widths:
            args = [chrome, "--headless", "--no-sandbox", "--no-proxy-server",
                    "--disable-dev-shm-usage", "--force-dark-mode",
                    f"--user-data-dir={temp}/chrome-{width}", f"--window-size={width},900",
                    "--virtual-time-budget=4000", "--dump-dom", frame.as_uri()]
            process = subprocess.run(args, capture_output=True, text=True, timeout=60)
            header = process.stdout[:500]
            if process.returncode or 'data-exp4-qa="passed"' not in header:
                raise RuntimeError(f"Chrome {width}: {header} {process.stderr[-600:]}")
            print(f"Chrome {width}px {'integrated' if integrated else 'two tabs'} passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    parser.add_argument("--chrome", default="/apps/chrome/bin/chrome")
    parser.add_argument("--integrated", action="store_true")
    args = parser.parse_args()
    verify(args.page, args.chrome, args.integrated)
