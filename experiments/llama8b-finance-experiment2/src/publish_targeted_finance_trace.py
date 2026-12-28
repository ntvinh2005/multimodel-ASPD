"""Publish the targeted trace plan or measured readback to the existing Workbench."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile

from freeze_tasks import digest, read
from publish_constraint_workbench import LIVE, PRIVATE, SRC, VIEWER, build_release, execute

PACKET=PRIVATE/"TARGETED_FINANCE_TRACE_V1.json"
OLD_PACKET=PRIVATE/"CONSTRAINT_PACKET_V3.json"
OLD_ARCHIVE=PRIVATE/"CONSTRAINT_MEASURED_57270810.json"
PLAN=VIEWER/"finance-em-experiment2-targeted-trace-plan.html"
PRIOR=VIEWER/"finance-em-experiment2-behavioral-controls-57284025.html"


def publish(job=None):
    os.umask(0o077)
    result=None
    if job is not None:
        run=PRIVATE/f"targeted-finance-trace-{job}"
        result=PRIVATE/f"TARGETED_FINANCE_TRACE_MEASURED_{job}.json"
        if not result.is_file():
            execute("bash",SRC/"run.sh",SRC/"run_targeted_finance_trace.py",
                    "readback",PACKET,run,OLD_PACKET,OLD_ARCHIVE,result,str(job))
        data=read(result)
        if data["status"]!="TERMINAL" or data["packet_sha256"]!=digest(PACKET) or data["job"]!=str(job):
            raise ValueError("Cached report does not match the targeted trace")
    release=PLAN if job is None else VIEWER/f"finance-em-experiment2-targeted-trace-{job}.html"
    build_release(OLD_ARCHIVE,release,consolidation=PRIVATE/"CONSTRAINT_CONSOLIDATED_57270810.json",
        factual=PRIVATE/"FACTUAL_CONFIRMATION_V1.json",factual_results=PRIVATE/"FACTUAL_CONFIRMATION_MEASURED_57279927.json",
        behavioral_controls=PRIVATE/"BEHAVIORAL_CONTROLS_V2.json",
        behavioral_results=PRIVATE/"BEHAVIORAL_CONTROLS_MEASURED_57284025.json",
        targeted_trace_packet=PACKET,targeted_trace_results=result)
    if any(f.is_file() and LIVE.read_bytes()==f.read_bytes() for f in (PRIOR,PLAN) if f!=release):
        with tempfile.TemporaryDirectory(prefix=".publish-targeted-finance-",dir=VIEWER) as d:
            stage=Path(d)/LIVE.name
            shutil.copyfile(release,stage)
            stage.replace(LIVE)
        print(f"Updated existing Workbench alias {LIVE}")
    print(release)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job",type=int)
    publish(p.parse_args().job)
