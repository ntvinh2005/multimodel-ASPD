"""Check the static correction panel and three-tab navigation in Chrome."""
import argparse
from pathlib import Path
import subprocess
import tempfile

PANEL = """
<script>
try {
 const expect=(value,msg)=>{if(!value)throw new Error(msg);};
 expect(document.querySelector("#profile").options.length===8,"eight profiles");
 const profile=document.querySelector("#profile");
 const alpha=document.querySelector("#alpha");
 expect(alpha.options.length===3,"three alphas");
 profile.value="combined";profile.dispatchEvent(new Event("change"));
 alpha.value="1";alpha.dispatchEvent(new Event("change"));
 expect(document.querySelector("#sites table").textContent.includes("7674"),"site and component");
 expect(document.querySelectorAll("#transfer tbody tr").length===3,"three owners");
 expect(document.querySelectorAll("#behavior tbody tr").length===18,"control rows");
 expect(getComputedStyle(alpha).backgroundColor==="rgb(255, 255, 255)","light controls");
 expect(getComputedStyle(alpha).color==="rgb(0, 0, 0)","black controls");
 document.documentElement.dataset.staticQa="passed";
}catch(e){document.documentElement.dataset.staticQa=e.message}
</script>
"""

TABS = """
<script>
try {
 const tab=document.querySelector("#tab-parameter-correction");
 document.querySelector("#tab-mechanism").dispatchEvent(new KeyboardEvent("keydown",{key:"End"}));
 if(tab.getAttribute("aria-selected")!=="true")throw new Error("third tab selection");
 if(document.querySelector("#parameter-correction").hidden)throw new Error("static tab hidden");
 const frame=document.querySelector("#parameter-correction iframe");
 if(!frame.srcdoc.includes("compact_bundle_sha256"))throw new Error("evidence missing");
 tab.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowRight"}));
 if(document.querySelector("#mechanism").hidden)throw new Error("previous tabs broken");
 document.documentElement.dataset.staticQa="passed";
}catch(e){document.documentElement.dataset.staticQa=e.message}
</script>
"""


INTEGRATED = """
<script>
try {
 const button=document.querySelector("#experiment4-open");
 const dialog=document.querySelector("#experiment4-dialog");
 if(!button||!document.querySelector("#repair-open"))throw new Error("missing retained panels");
 button.click();
 if(!dialog.open)throw new Error("dialog did not open");
 const frame=dialog.querySelector("iframe");
 const page=new DOMParser().parseFromString(frame.srcdoc,"text/html");
 if(!page.querySelector("#tab-parameter-correction"))throw new Error("missing static tab");
 const old=document.querySelector("#repair-dialog iframe").srcdoc;
 if(!old.includes('value="full_sequence"')||!old.includes("historical_result_sha256"))
   throw new Error("retained Experiment 3 sequence readback missing");
 document.documentElement.dataset.staticQa="passed";
}catch(e){document.documentElement.dataset.staticQa=e.message}
</script>
"""


def check(path, script, widths, chrome):
    with tempfile.TemporaryDirectory(prefix="aspd-static-browser-") as temp:
        f = Path(temp) / "verify.html"
        f.write_text(path.read_text().replace("</body>", script + "</body>"))
        for width in widths:
            command = [chrome, "--headless", "--no-sandbox", "--no-proxy-server",
                       "--disable-dev-shm-usage", "--force-dark-mode",
                       f"--user-data-dir={temp}/profile-{width}", f"--window-size={width},950",
                       "--virtual-time-budget=4000", "--dump-dom", f.as_uri()]
            completed = subprocess.run(command, text=True, capture_output=True, timeout=60)
            if completed.returncode or 'data-static-qa="passed"' not in completed.stdout[:500]:
                raise ValueError(completed.stdout[:500] + completed.stderr[-700:])
            print(f"{path.name}: Chrome {width}px passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chrome", default="/apps/chrome/bin/chrome")
    parser.add_argument("--integrated", type=Path)
    args = parser.parse_args()
    check(args.output / "PARAMETER_CORRECTION.html", PANEL, (1480, 460), args.chrome)
    check(args.output / "WORKBENCH.html", TABS, (1480,), args.chrome)
    if args.integrated:
        check(args.integrated, INTEGRATED, (1480,), args.chrome)
