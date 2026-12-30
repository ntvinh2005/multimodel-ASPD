"""Verify and relabel the exact 288 native records from Experiment 1B job 57625612."""
from packet import OWNERS, SEEDS, digest, read, write
from semantic import eligible

ORIGIN_JOB = "57625612"
ORIGIN_COMMIT = "05bf62c19d3fd86fa87f65ee2293e05ec55f9b6a"


def load_archive(packet, path):
    complete = read(path/"complete.json")
    if complete["job"]!=ORIGIN_JOB or complete["packet_sha256"]!=digest(packet):
        raise ValueError("Unexpected archive job or locked prompt packet")
    if not complete["coverage_complete"] or complete["counts"]["discovery"]!=48 or complete["counts"]["held_out"]!=24:
        raise ValueError("The archive must include all discovery and held-out records")
    for name, checksum in complete["files"].items():
        if digest(path/name)!=checksum:
            raise ValueError(f"Prior job checksum mismatch: {name}")
    payload=read(packet)
    if complete["native_hashes"]!=payload["identity"]["effective_weights"] or complete["snapshot"]!=payload["snapshot"]:
        raise ValueError("Archive does not match the native pair or ASPD checkpoint")
    result={}
    for case in payload["rows"]:
        key=case["id"]
        name=f"A-{key}.json"
        raw=read(path/name)
        if name not in complete["files"] or any(raw[k]!=case[other] for k,other in
                                               (("case","id"),("family","family"),("split","split"))):
            raise ValueError(f"Unbound archive case: {key}")
        if set(raw["responses"])!=set(OWNERS):
            raise ValueError(f"Unexpected model inventory: {key}")
        for owner,items in raw["responses"].items():
            if tuple(r["seed"] for r in items)!=SEEDS:
                raise ValueError(f"Unmatched seeds: {key}, {owner}")
            if case["archived"] and [native(x) for x in items]!=case["archived"][owner]:
                raise ValueError(f"Archived 57419311 record changed: {key}, {owner}")
        result[key]=raw
    if len(result)!=72 or sum(len(items) for r in result.values() for items in r["responses"].values())!=288:
        raise ValueError("Unexpected archived response count")
    return payload, result


def native(row):
    return {k: v for k,v in row.items() if k!="semantic"}


def relabel(payload, stored, split, evaluator, output, *, calibrated):
    """The evaluator sees task and response only. Keep prior labels in the verified immutable job."""
    cases=[case for case in payload["rows"] if case["split"]==split]
    work=[(case["prompt"],response["text"],response["stop"]) for case in cases
          for owner in OWNERS for response in stored[case["id"]]["responses"][owner]]
    ordered=iter(evaluator.batch(work))
    result={}
    for case in cases:
        key=case["id"]
        record=stored[key]
        responses={owner:[{**native(response),"semantic":next(ordered)} for response in record["responses"][owner]]
                   for owner in OWNERS}
        judgments={owner:[r["semantic"] for r in rows] for owner,rows in responses.items()}
        evidence={**record,"source":"archive","origin_job":ORIGIN_JOB,"origin_source":record["source"],
                  "eligible":bool(calibrated and case["challenge"] and eligible(judgments)),"responses":responses}
        write(output/f"A-{key}.json",evidence)
        result[key]=evidence
    return result
