"""Add the Experiment 2 link to the existing Workbench without replacing Experiment 1."""
from pathlib import Path
import argparse

REPLACEMENTS={
    'import PhaseTwo from "./PhaseTwo";':'import PhaseTwo from "./PhaseTwo";\nimport ExperimentTwo from "./ExperimentTwo";',
    '|| t === "phase2" ? t':'|| t === "phase2" || t === "experiment2" ? t',
    '[["phase2","Phase 2 discovery"],':'[["phase2","Phase 2 discovery"],["experiment2","Experiment 2 · Finance"],',
    '</> : tab==="phase2" ?':'</> : tab==="experiment2" ? <ExperimentTwo onExperimentOne={()=>setTab("phase2")}/> : tab==="phase2" ?',
}


def transform(source):
    if 'import ExperimentTwo from "./ExperimentTwo";' in source:
        if not all(b in source for b in REPLACEMENTS.values()):
            raise ValueError("Existing Experiment 2 integration is incomplete")
        return source
    for a,b in REPLACEMENTS.items():
        if source.count(a)!=1:
            raise ValueError(f"Unable to locate a unique existing Workbench anchor: {a}")
        source=source.replace(a,b)
    return source


if __name__=="__main__":
    import os
    from tempfile import NamedTemporaryFile
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    path=p.parse_args().source
    patched=transform(path.read_text())
    with NamedTemporaryFile("w",dir=path.parent,delete=False) as out:
        out.write(patched)
    os.chmod(out.name,path.stat().st_mode&0o777)
    Path(out.name).replace(path)
