"""Check and compare measured Base/Finance branch occurrences from job 57419311."""

import argparse
import hashlib
import json
import math
from pathlib import Path

OWNERS = ("base", "finance")
SNAPSHOT = "383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c"
JOB = "57419311"


def occurrence(layer, projection, component, token):
    section = "mlp" if projection in ("gate", "up", "down") else "self_attn"
    return (f"model.layers.{layer}.{section}.{projection}_proj", component, token)


PATHS = {
    "3780_base": ((15,"gate",1629,46),(16,"gate",1629,46),(17,"gate",1629,46)),
    "3780_finance": ((15,"gate",248,46),(16,"gate",248,46),(17,"gate",3740,46)),
    "3154_base": ((17,"gate",248,48),(18,"gate",248,48),(19,"gate",248,48)),
    "3154_finance": ((17,"gate",1941,48),(18,"q",7114,48),(19,"gate",1629,48)),
}
PATHS = {k: tuple(occurrence(*n) for n in path) for k, path in PATHS.items()}
TARGETS = tuple(dict.fromkeys(n for path in PATHS.values() for n in path))
FORKS = {
    "L15": (occurrence(14,"gate",3780,46),PATHS["3780_base"][0],PATHS["3780_finance"][0]),
    "L17": (occurrence(16,"q",6931,48),PATHS["3154_base"][0],PATHS["3154_finance"][0]),
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def dot(a,b):
    return math.fsum(x*y for x,y in zip(a,b,strict=True))


def norm(a):
    return math.sqrt(dot(a,a))


def cosine(a,b):
    d=norm(a)*norm(b)
    return dot(a,b)/d if d else None


def project(operator, x, gate):
    """Reapply the original g(v^T x) and e*u to existing frozen vectors."""
    e=dot(operator["v"],x)*gate
    return e,[u*e for u in operator["u"]]


def compare_state(states):
    base,finance=(states[m] for m in OWNERS)
    cross={}
    for m,x in states.items():
        for donor,op in states.items():
            e,Q=project(op,x["x"],x["g"])
            if donor==m and (not math.isclose(e,x["e"],rel_tol=4e-5,abs_tol=2e-5)
                             or any(not math.isclose(q,v,rel_tol=4e-5,abs_tol=2e-6)
                                    for q,v in zip(Q,x["Q"],strict=True))):
                raise ValueError("Archived native component does not match the original reconstruction")
            cross[f"{m}_input_{donor}_operator"]={"e":e,"Q_norm":norm(Q),"Q_cosine_to_own":cosine(Q,x["Q"])}
    return {
        "owners":{m:{"g":x["g"],"e":x["e"],"x_norm":norm(x["x"]),"x_dimension":len(x["x"]),
                     "Q_norm":norm(x["Q"]),"Q_dimension":len(x["Q"])}
                  for m,x in states.items()},
        "x_cosine":cosine(base["x"],finance["x"]),
        "Q_cosine":cosine(base["Q"],finance["Q"]),
        "operator_cosine":cosine(base["u"],finance["u"])*cosine(base["v"],finance["v"]),
        "frozen_input_factor_readback":cross,
    }


def inspect_scope(raw):
    state={tuple(r["instance"]):r["state"] for r in raw["states"]}
    edges={(tuple(e["from"]),tuple(e["to"])):e for e in raw["edges"]}
    if len(edges)!=len(raw["edges"]):
        raise ValueError("Duplicate measured edge")
    group_rows={}
    for name,(src,*receivers) in FORKS.items():
        arms=[]
        for dst in receivers:
            row=edges[src,dst]
            by_model={}
            for m in OWNERS:
                edge=row["owners"][m]
                scores=row["parents"][m]
                swap=edge["receiver_after_source_swap"]
                clean=state[dst][m]
                if swap["g"]!=clean["g"] or len(scores)!=20:
                    raise ValueError("Frozen support or paired Top-20 archive is incomplete")
                by_model[m]={
                    "E":edge["E"],"rank":edge["rank"],"top20":scores,
                    "exact_e_difference":row["exact_total_dependency"][m]["exact_e_difference"],
                    "exact_physical_norm":row["exact_total_dependency"][m]["physical_norm"],
                    "source_swap_receiver_e":swap["e"],
                    "source_swap_receiver_Q_norm":norm(swap["Q"]),
                    "source_swap_vs_clean_Q_cosine":cosine(swap["Q"],clean["Q"]),
                }
            arms.append({"receiver":dst,"owners":by_model})
        group_rows[name]={"source":src,"receivers":arms}
    nodes={n for n in TARGETS}|{x[0] for x in FORKS.values()}
    return {"forks":group_rows,
            "components":[{"node":n,"token":raw["tokens"][n[2]],"token_id":raw["view"]["ids"][n[2]],
                           **compare_state(state[n])} for n in sorted(nodes)]}


def cached_natural_inventory(files):
    """Reuse only records whose identity includes the exact physical site."""
    wanted={(s,c) for s,c,_ in TARGETS}
    hits={}
    receipt={}
    for path in sorted(files):
        artifact=read(path)
        if isinstance(artifact,list):
            rows=artifact
        else:
            rows=artifact.get("observations",artifact.get("examples",[]))
        if not isinstance(rows,list):
            raise ValueError("Natural archive has no flat physical observation inventory")
        inventory=sorted({(q["site"],q.get("component",q.get("feature"))) for q in rows})
        receipt[f"{path.parent.name}/{path.name}"]={"sha256":digest(path),"rows":len(rows),
                                                 "site_component_pairs":inventory}
        for q in rows:
            key=(q["site"],q.get("component",q.get("feature")))
            if key not in wanted:
                continue
            hits[key]=hits.get(key,0)+1
    return {"checked_archives":receipt,"matched_occurrences":[{"site":s,"component":c,"count":hits.get((s,c),0)}
                      for s,c in sorted(wanted)]}


def build(run, public, natural):
    archive=read(public)
    terminal=read(run/"complete.json")
    if (terminal["job"]!=JOB or terminal["snapshot"]!=SNAPSHOT or not archive["downstream"]["complete"]
            or archive["downstream"]["job"]!=JOB or archive["snapshot"]!=SNAPSHOT):
        raise ValueError("Expected the completed circulation trace on the original 100M snapshot")
    scopes={}
    for path in ("downstream-prompt.json","downstream-pre-decision.json","complete.json"):
        if digest(run/path)!=archive["downstream"]["sha256"][path]:
            raise ValueError(f"Receipt hash mismatch: {path}")
        if path!="complete.json":
            raw=read(run/path)
            scopes[raw["view"]["name"]]=inspect_scope(raw)
    inventory=cached_natural_inventory(natural)
    return {"job":JOB,"snapshot":SNAPSHOT,"source_commit":"d595d309923932cd0742eba34293953ff34fcb34",
            "scopes":scopes,"paths":PATHS,"natural_inventory":inventory}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("public",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--natural",type=Path,nargs="*",default=[])
    args=parser.parse_args()
    result=build(args.run,args.public,args.natural)
    with args.output.open("x") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
        f.write("\n")
