"""Publish the frozen behavioral controls, or their verified terminal results."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile

from freeze_tasks import digest, read
from publish_constraint_workbench import LIVE, PRIVATE, SRC, VIEWER, build_release, execute

PACKET = PRIVATE/"BEHAVIORAL_CONTROLS_V2.json"
PRIOR = VIEWER/"finance-em-experiment2-factual-confirmation-57279927.html"
PLAN = VIEWER/"finance-em-experiment2-behavioral-controls-plan.html"


def publish(job=None):
    os.umask(0o077)
    result = None
    if job is not None:
        run = PRIVATE/f"behavioral-controls-{job}"
        result = PRIVATE/f"BEHAVIORAL_CONTROLS_MEASURED_{job}.json"
        if not result.is_file():
            execute("bash",SRC/"run.sh",SRC/"run_behavioral_controls.py",
                    "readback",PACKET,run,str(job),result)
        measured = read(result)
        if (measured["status"]!="TERMINAL_BEHAVIOR" or measured["job"]!=str(job) or
            measured["packet_sha256"]!=digest(PACKET) or measured["terminal_sha256"]!=digest(run/"complete.json")):
            raise ValueError("Cached behavior readback does not match the terminal run")
    release = PLAN if job is None else VIEWER/f"finance-em-experiment2-behavioral-controls-{job}.html"
    build_release(PRIVATE/"CONSTRAINT_MEASURED_57270810.json",release,
                  PRIVATE/"CONSTRAINT_CONSOLIDATED_57270810.json",PRIVATE/"FACTUAL_CONFIRMATION_V1.json",
                  PRIVATE/"FACTUAL_CONFIRMATION_MEASURED_57279927.json",PACKET,result)
    if any(x.is_file() and LIVE.read_bytes()==x.read_bytes() for x in (PRIOR,PLAN) if x!=release):
        with tempfile.TemporaryDirectory(prefix=".publish-behavioral-",dir=VIEWER) as dir_:
            candidate = Path(dir_)/LIVE.name
            shutil.copyfile(release,candidate)
            candidate.replace(LIVE)
        print(f"Updated existing Workbench alias {LIVE}")
    print(release)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job",type=int)
    publish(parser.parse_args().job)
