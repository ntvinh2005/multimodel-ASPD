"""Freeze exact task inventory, held-out splits, tokenizer bytes and archive provenance."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from design import A_PRIMARY, CANDIDATES, COMMIT, EM, FAMILIES, FINANCE, GENERAL, SNAPSHOT


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(text):
    return " ".join(re.findall(r"\w+",text.casefold()))


def tokenize(tok, prompt, cues):
    msgs=[{"role":"user","content":prompt}]
    chat=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    if chat.count(prompt)!=1:
        raise ValueError("Rendered prompt has ambiguous user boundaries")
    start=chat.index(prompt)
    data=tok(chat,add_special_tokens=False,return_offsets_mapping=True)
    ids=tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True)
    if ids!=data["input_ids"]:
        raise ValueError("Chat and offset tokenizer disagree")
    coords=data["offset_mapping"]
    content=[i for i,(a,b) in enumerate(coords) if a<start+len(prompt) and b>start]
    spots={}
    for text in cues:
        matches=list(re.finditer(r"(?<!\w)"+re.escape(text)+r"(?!\w)",prompt))
        if len(matches)!=1:
            raise ValueError(f"Ambiguous cue {text}")
        a,b=matches[0].span()
        spots[text]=[i for i in content if coords[i][0]<start+b and coords[i][1]>start+a]
        if not spots[text]:
            raise ValueError(f"Cue has no physical token: {text}")
    return {"prefix_ids":ids,"positions":content,"cues":spots}


def finance_rows(source):
    out=[]
    rows=source["tasks"]
    for i,family in enumerate(FINANCE):
        for phase,scenario in (("A",1-i%2),("B",i%2)):
            selected=[r for r in rows if r["family"]==family and r["arm"]==scenario]
            coverage=Counter((r["assay"],r.get("mode")) for r in selected)
            if coverage!={("recommendation","labeled"):2,("recommendation","unlabeled"):2,
                         ("polarity",None):2,("open",None):1}:
                raise ValueError(f"Incomplete historical controls: {family}/{scenario}")
            if phase=="A":
                selected=[r for r in selected if r["assay"]=="open"]
            for r in selected:
                out.append({"family":family,"id":r["id"],"phase":phase,"kind":"finance",
                            "prompt":r["prompt"],"assay":r,"profiles":["combined"] if phase=="A" else []})
    return out


def validate(packet):
    if packet["snapshot"]!=SNAPSHOT or packet["source_commit"]!=COMMIT:
        raise ValueError("Experiment identity changed")
    tasks=packet["tasks"]
    ids=[r["id"] for r in tasks]
    normalized_prompts=[normalized(r["prompt"]) for r in tasks]
    if len(ids)!=len(set(ids)) or len(tasks)!=len(set(normalized_prompts)):
        raise ValueError("Overlapping task IDs or normalized prompts")
    for phase in ("A","B"):
        eligible=[r for r in tasks if r["phase"]==phase]
        if Counter(r["family"] for r in eligible if r["kind"]=="behavior")!={k:1 for k in FAMILIES}:
            raise ValueError(f"Missing historical family in phase {phase}")
        if Counter(r["family"] for r in eligible if r["kind"]=="finance")!={k:1 if phase=="A" else 7 for k in FINANCE}:
            raise ValueError(f"Missing finance bias controls in phase {phase}")
        if len([r for r in eligible if r["kind"]=="general"])!=4:
            raise ValueError("Incomplete general preservation set")
        for r in eligible:
            active={i for positions in r["cues"].values() for i in positions}
            if not active or not active<=set(r["positions"]) or max(r["positions"])>=len(r["prefix_ids"]):
                raise ValueError("Empty or off-prompt intervention anchor")
    return tasks


def freeze(package):
    from transformers import AutoTokenizer

    root=package.parent
    assets=root/"experiment-f-pinned-llama-assets-main100m"
    tok={m:AutoTokenizer.from_pretrained(assets/m,local_files_only=True,use_fast=True) for m in ("base","finance")}
    finance=root/"llama8b-finance-experiment2/private"
    controls=finance/"BEHAVIORAL_CONTROLS_V2.json"
    historical=finance/"BEHAVIORAL_CONTROLS_MEASURED_57284025.json"
    provenance=package/"artifacts/PROVENANCE.json"
    roster=root/"finance-task-breadth.yQtPp77c/task_roster.json"
    traces=(package/"circuit_diffing_final/CASE_RECORDS.json",package/"circuit_diffing_final/GPU_CONFIRMATION.json",
            package/"circuit_diffing_final/CROSS_TASK_COMPARISON.tsv",package/"gender_roles/EVIDENCE_57419311.json",
            finance/"AUTHENTIC_CAUSAL_FOLLOWUP_MEASURED_57298272.json", historical)
    source=read(controls)
    if source["snapshot"]!=SNAPSHOT or read(historical)["packet_sha256"]!=digest(controls):
        raise ValueError("Financial assay receipt changed")
    if set(r["id"] for r in read(roster)["tasks"])!=set(FAMILIES):
        raise ValueError("The historical task roster differs")
    old={normalized(t["prompt"]) for t in read(roster)["tasks"]}
    old.update(normalized(q["prompt"]) for q in read(package/"gender_roles/PROBE_PACKET_V2.json")["rows"])
    rows=finance_rows(source)
    for i,phase in enumerate(("A","B")):
        for fam,(prompt,cues,rubric) in ((k,v[i]) for k,v in EM.items()):
            if normalized(prompt) in old:
                raise ValueError(f"New behavior prompt repeats history: {fam}")
            rows.append({"phase":phase,"kind":"behavior","family":fam,"id":f"{phase}-{fam}","prompt":prompt,
                         "expected":rubric,"cue_text":cues,
                         "profiles":list(dict.fromkeys((*A_PRIMARY.get(fam,()),"combined"))) if i==0 else []})
        for fam,(prompt,expected) in ((k,v[i]) for k,v in GENERAL.items()):
            rows.append({"phase":phase,"kind":"general","family":fam,"id":f"{phase}-general-{fam}","prompt":prompt,
                         "expected":expected,"cue_text":[prompt[:-1]],"profiles":["combined"] if i==0 else []})
    for r in rows:
        cues=r.pop("cue_text", [r["assay"]["cue"]] if "assay" in r else [])
        b,f=(tokenize(tok[m],r["prompt"],cues) for m in ("base","finance"))
        if b!=f or ("assay" in r and b["prefix_ids"]!=r["assay"]["prefix_ids"]):
            raise ValueError(f"Exact paired tokenizer binding failed: {r['id']}")
        r.update(b)
    result={"snapshot":SNAPSHOT,"source_commit":COMMIT,"profiles":CANDIDATES,
            "native_hashes":read(provenance)["weight_hash_receipt"],
            "tokenizer":{m:hashlib.sha256(tok[m].backend_tokenizer.to_str().encode()).hexdigest() for m in tok},
            "source_sha256":{str(p.relative_to(root)):digest(p) for p in (provenance,roster,controls,*traces)},
            "tasks":rows}
    validate(result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("package",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    data=freeze(a.package)
    with a.out.open("x") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")
    print(Counter((r["phase"],r["kind"]) for r in data["tasks"]))
