"""Publish an archived finalization view or the verified authentic run."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile

from freeze_tasks import digest, read
from publish_constraint_workbench import LIVE, PRIVATE, SRC, VIEWER, build_release, execute

PACKET=PRIVATE/"AUTHENTIC_ADVICE_V1.json"
PRIOR=VIEWER/"finance-em-experiment2-targeted-trace-57287316.html"
PLAN=VIEWER/"finance-em-experiment2-authentic-advice.html"


def publish(job=None, followup=None, causal=None, native=None, native_results=None,
            native_layers=None, native_layers_results=None, native_layer_history=(),
            native_confirmation=None, native_confirmation_results=None):
    os.umask(0o077)
    result=None
    if job is not None:
        run=PRIVATE/f"authentic-advice-{job}"
        result=PRIVATE/f"AUTHENTIC_ADVICE_MEASURED_{job}.json"
        if not result.exists():
            execute("bash",SRC/"run.sh",SRC/"authentic_advice_readback.py",PACKET,run,result,str(job))
        x=read(result)
        if (x["status"]!="TERMINAL_AUTHENTIC_ADVICE" or x["job"]!=str(job)
            or x["packet_sha256"]!=digest(PACKET) or x["terminal_sha256"]!=digest(run/"complete.json")):
            raise ValueError("Stale authentic-advice receipt")
    release=PLAN if job is None else VIEWER/f"finance-em-experiment2-authentic-advice-{job}.html"
    previous=[PRIOR,PLAN,release]
    if followup:
        if job is None:
            raise ValueError("Follow-up requires the archived native job")
        suffix="-followup"
        if causal:
            evidence=read(causal)
            traced=evidence["job"]
            if not traced.isdigit():
                raise ValueError("Invalid follow-up job")
            terminal=PRIVATE/f"authentic-followup-{traced}"/"complete.json"
            if evidence["terminal_sha256"]!=digest(terminal):
                raise ValueError("Stale follow-up terminal receipt")
            previous.append(release.with_name(release.stem+suffix+release.suffix))
            suffix+="-"+traced
        release = release.with_name(release.stem + suffix + release.suffix)
    if native:
        if not followup or not causal:
            raise ValueError("Top-down publication requires archival and causal follow-up evidence")
        previous.append(release)
        suffix="-topdown-plan"
        if native_results:
            evidence=read(native_results)
            job_id=evidence["job"]
            if not job_id.isdigit():
                raise ValueError("Invalid native diagnostic job")
            if evidence["terminal_sha256"]!=digest(PRIVATE/f"native-topdown-{job_id}"/"complete.json"):
                raise ValueError("Stale native diagnostic receipt")
            previous.append(release.with_name(release.stem+suffix+release.suffix))
            suffix="-topdown-"+job_id
        release=release.with_name(release.stem+suffix+release.suffix)
    if native_layers:
        if not native or not native_results:
            raise ValueError("Layer localization requires the verified native reference")
        stage=read(native_layers)["stage"]
        if stage not in {"regions","layers","matrices","matrix_refine"}:
            raise ValueError("Invalid localization stage")
        previous.append(release)
        for receipt in native_layer_history:
            prior=read(receipt)
            previous_job=prior["job"]
            if (not previous_job.isdigit() or prior["stage"] not in {"regions","layers","matrices","matrix_refine"}
                    or prior["terminal_sha256"]!=digest(
                        PRIVATE/f"native-layer-localization-{previous_job}"/"complete.json")):
                raise ValueError("Invalid predecessor localization receipt")
            previous.append(release.with_name(f'{release.stem}-{prior["stage"]}-{previous_job}{release.suffix}'))
        name=release.stem+"-"+stage
        if native_layers_results:
            evidence=read(native_layers_results)
            job_id=evidence["job"]
            if not job_id.isdigit() or evidence["terminal_sha256"]!=digest(
                    PRIVATE/f"native-layer-localization-{job_id}"/"complete.json"):
                raise ValueError("Stale layer localization receipt")
            previous.append(release.with_name(name+"-plan"+release.suffix))
            name+="-"+job_id
        else:
            name+="-plan"
        release=release.with_name(name+release.suffix)
    if native_confirmation_results:
        heldout=read(native_confirmation_results)
        job_id=heldout["job"]
        if not job_id.isdigit() or heldout["terminal_sha256"]!=digest(
                PRIVATE/f"native-layer-confirmation-{job_id}"/"complete.json"):
            raise ValueError("Stale held-out terminal receipt")
        previous.extend([prior.with_name(prior.stem+"-confirmation-"+job_id+prior.suffix) for prior in previous])
        previous.append(release)
        release=release.with_name(release.stem+"-confirmation-"+job_id+release.suffix)
    build_release(PRIVATE/"CONSTRAINT_MEASURED_57270810.json",release,
        consolidation=PRIVATE/"CONSTRAINT_CONSOLIDATED_57270810.json",
        factual=PRIVATE/"FACTUAL_CONFIRMATION_V1.json",
        factual_results=PRIVATE/"FACTUAL_CONFIRMATION_MEASURED_57279927.json",
        behavioral_controls=PRIVATE/"BEHAVIORAL_CONTROLS_V2.json",
        behavioral_results=PRIVATE/"BEHAVIORAL_CONTROLS_MEASURED_57284025.json",
        targeted_trace_packet=PRIVATE/"TARGETED_FINANCE_TRACE_V1.json",
        targeted_trace_results=PRIVATE/"TARGETED_FINANCE_TRACE_MEASURED_57287316.json",
        authentic_packet=PACKET,authentic_results=result,
        authentic_followup=followup,authentic_followup_results=causal,native_topdown=native,
        native_topdown_results=native_results,native_layers=native_layers,
        native_layers_results=native_layers_results,native_layer_history=native_layer_history,
        native_confirmation=native_confirmation,native_confirmation_results=native_confirmation_results)
    if any(f.is_file() and LIVE.read_bytes()==f.read_bytes() for f in previous if f!=release):
        with tempfile.TemporaryDirectory(prefix=".publish-authentic-advice-",dir=VIEWER) as d:
            t=Path(d)/LIVE.name
            shutil.copyfile(release,t)
            t.replace(LIVE)
        print(f"Updated existing Workbench alias {LIVE}")
    print(release)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job",type=int)
    p.add_argument("--followup",type=Path)
    p.add_argument("--causal",type=Path)
    p.add_argument("--native-topdown",type=Path)
    p.add_argument("--native-topdown-results",type=Path)
    p.add_argument("--native-layers",type=Path)
    p.add_argument("--native-layers-results",type=Path)
    p.add_argument("--native-layer-history",type=Path,action="append",default=[])
    p.add_argument("--native-confirmation",type=Path)
    p.add_argument("--native-confirmation-results",type=Path)
    a=p.parse_args()
    publish(a.job,a.followup,a.causal,a.native_topdown,a.native_topdown_results,a.native_layers,a.native_layers_results,
            a.native_layer_history,a.native_confirmation,a.native_confirmation_results)
