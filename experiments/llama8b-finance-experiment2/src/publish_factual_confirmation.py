"""Publish a terminal, verified factual follow-up to the existing private Workbench."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile

from freeze_tasks import digest, read
from publish_constraint_workbench import LIVE, PRIVATE, SRC, VIEWER, build_release, execute

PACKET = PRIVATE/"FACTUAL_CONFIRMATION_V1.json"
SOURCE = "57270810"


def publish(job):
    os.umask(0o077)
    run = PRIVATE/f"factual-confirmation-{job}"
    result = PRIVATE/f"FACTUAL_CONFIRMATION_MEASURED_{job}.json"
    release = VIEWER/f"finance-em-experiment2-factual-confirmation-{job}.html"
    archived = VIEWER/f"finance-em-experiment2-consolidated-{SOURCE}.html"
    if not result.is_file():
        execute("bash",SRC/"run.sh",SRC/"factual_confirmation_readback.py",PACKET,run,str(job),result)
    r = read(result)
    if (r["job"]!=str(job) or r["status"]!="TERMINAL" or r["packet_sha256"]!=digest(PACKET) or
        r["terminal_sha256"]!=digest(run/"complete.json")):
        raise ValueError("Cached result is not the current verified terminal receipt")
    build_release(PRIVATE/f"CONSTRAINT_MEASURED_{SOURCE}.json",release,
                  PRIVATE/f"CONSTRAINT_CONSOLIDATED_{SOURCE}.json",PACKET,result)
    if LIVE.read_bytes()==archived.read_bytes():
        with tempfile.TemporaryDirectory(prefix=".publish-factual-",dir=VIEWER) as root:
            tmp = Path(root)/LIVE.name
            shutil.copyfile(release,tmp)
            tmp.replace(LIVE)
        print(f"Updated existing private Workbench alias {LIVE}")
    else:
        print("Saved the verified release separately because the live alias changed")
    print(release)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",type=int)
    publish(p.parse_args().job)
