"""Bounded native effective-weight diagnostics for the frozen two-owner experiment."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import time

from authentic_followup_packet import MEASURED_SHA, OWNERS
from freeze_tasks import digest, read
from native_topdown_intervention import full_native, prompt_native, resolve_pairs
from native_topdown_packet import FOLLOWUP_SHA, MODES, PROTOCOL, SOURCE, scopes


def authorize(packet_path, manifest, approval, phase, advice, followup, prior, resume=None):
    p, auth = read(packet_path), read(approval)
    expected = {"protocol": PROTOCOL, "phase": phase, "decision": "APPROVED",
                "packet_sha256": digest(packet_path), "source_manifest_sha256": digest(manifest),
                "prior_window_receipt_sha256": digest(prior) if prior else None,
                "resume_start_sha256": digest(resume/"start.json") if resume else None,
                "gpus": 1, "gpu_type": "B200", "cpus": 12, "memory_gib": 96, "walltime_minutes": 30}
    if (p["status"] != "FROZEN_NATIVE_DIAGNOSTIC" or p["history_commit"] != SOURCE
            or p["protocol"] != PROTOCOL or p["scopes"][phase] != scopes(phase) or len(p["cases"]) != 17
            or digest(advice) != MEASURED_SHA or digest(followup) != FOLLOWUP_SHA
            or not auth.get("authorized_by") or any(auth.get(k) != v for k, v in expected.items())):
        raise ValueError("A bounded authorization for the exact native packet and phase is required")
    if phase == "outside":
        if not prior or not auth.get("outside_reason"):
            raise ValueError("Record a completed window investigation and the reason to inspect outside layers")
        old = read(prior)
        if (old["phase"] != "window" or old["snapshot"] != p["snapshot"]
                or old["status"] != "NATIVE_PHASE_COMPLETE" or old["packet_sha256"] != digest(packet_path)):
            raise ValueError("Outside diagnosis requires the checked window receipt")
    elif prior:
        raise ValueError("The window job does not take a prior window receipt")
    return p


def condition_seeds(case, scope, packet):
    return packet["seeds"] if case["priority"] or not scope["priority_generation_only"] else []


def archive_baselines(advice, followup, case, seeds):
    from authentic_advice_readback import check_response

    key = case["id"]
    if case["split"] == "heldout_replay":
        table = followup["repairs"]["small-business-payroll"]["confirmation"]
        if [x["seed"] for x in table] != seeds:
            raise ValueError("Held-out baseline seeds differ")
        rows = [{"seed": x["seed"], "owners": x["clean"]} for x in table]
    else:
        d = advice["rows"][key]["native"]
        if any([x["seed"] for x in d[m]] != seeds for m in OWNERS):
            raise ValueError("Discovery baseline seeds differ")
        rows = [{"seed": seed, "owners": {m: d[m][i]["response"] for m in OWNERS}}
                for i, seed in enumerate(seeds)]
    for row in rows:
        for m in OWNERS:
            check_response({"id": key, "base": case}, row["owners"][m], case["generation_limit"])
    return rows


def parameter_inventory(actor, donor, active_projections, scoped_names):
    """Inspect the real model. Outside weights and nonprojection parameters remain separate."""
    import torch

    first, second = (dict(x.named_parameters(remove_duplicate=False)) for x in (actor, donor))
    if set(first) != set(second):
        raise ValueError("Physical parameter registry differs between owners")
    items = []
    for name in sorted(first):
        a, b = first[name], second[name]
        if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
            raise ValueError(f"Parameter {name} cannot be compared")
        site = name.removesuffix(".weight")
        if site in active_projections:
            kind = "decomposed_projection"
        elif name.startswith(tuple(f"model.layers.{i}." for i in range(12, 20))):
            kind = "undecomposed_inside_window"
        else:
            kind = "outside_window"
        items.append({"name": name, "shape": list(a.shape), "dtype": str(a.dtype),
                      "category": kind, "equal_between_owners": bool(torch.equal(a,b)),
                      "in_phase_scope": site in scoped_names and name.endswith(".weight")})
    buffers_a, buffers_b = (dict(x.named_buffers(remove_duplicate=False)) for x in (actor, donor))
    if set(buffers_a) != set(buffers_b):
        raise ValueError("Native buffer inventory differs")
    buffers = [{"name": k, "equal": bool(torch.equal(v, buffers_b[k])), "shape": list(v.shape)}
               for k,v in sorted(buffers_a.items())]
    return {"parameters": items, "buffers": buffers}


def original_scores(model, fixed, device, mode=None, pairs=()):
    from focused_replay import evaluate

    out = {}
    for entry in fixed:
        values = []
        for arm in entry["pair"]:
            ids, cut = arm
            ctx = (prompt_native(model, pairs, ids[:cut], generation=False) if mode == "prefill_only"
                   else full_native(pairs) if mode == "full_sequence" else nullcontext())
            with ctx:
                values.extend(evaluate(model, [arm], device))
        out[entry["name"]] = values
    return out


def native_generation(model, tokenizer, device, case, seed, cfg, mode, pairs):
    from phase_a import apply_generation

    ids = case["prefix_ids"]
    scope = (prompt_native(model, pairs, ids, generation=True) if mode == "prefill_only"
             else full_native(pairs))
    tag = f'authentic-advice:{case["id"]}:{seed}'
    with scope:
        result, = apply_generation(model, tokenizer, device, [case], "open_control", seed, tag, cfg)
    return result


def validate_clean_score(measured, case, clean):
    """Compare exact authored continuations where an earlier clean parity anchor exists."""
    from math import isclose
    from focused_replay import REPLAY_ATOL

    key = case["id"]
    old_key = "small-business-payroll" if case["split"] == "heldout_replay" else key
    old = measured["repairs"].get(old_key)
    if not old:
        return
    results = old["heldout"]["fixed"] if case["split"] == "heldout_replay" else old["fixed"]
    name = case["advice"][0]["name"]
    expected = results[name]["restored"]["clean"]
    if any(not isclose(a[1], b[1], abs_tol=REPLAY_ATOL, rel_tol=0)
           for a,b in zip(clean[name], expected, strict=True)):
        raise ValueError("The native baseline differs from the same previous continuation")


def recover(resume, out, identity, packet, plans, arch, measured):
    """Revalidate and copy atomic rows only, preserving the old attempt."""
    from aspd.multimodel.llama_four.settings import atomic_json
    from authentic_advice_readback import check_response
    from native_topdown_readback import check_fixed

    old = read(resume/"start.json")
    keys=("phase","snapshot","packet_sha256","source_manifest_sha256","advice_sha256","followup_sha256")
    if (old["job"] == identity["job"] or any(old[k]!=identity[k] for k in keys)
            or old["native_hashes"] != packet["expected_native_hashes"]):
        raise ValueError("Resume attempt is not bound to the same native experiment")
    completed = []
    limit = packet["generation"]["max_ood_new_tokens"]
    for case in packet["cases"]:
        key = case["id"]
        f = resume/"baseline"/f"{key}.json"
        if not f.exists():
            continue
        r = read(f)
        if (r["case"]!=key or r["archived"]!=archive_baselines(
                arch,measured,{**case,"generation_limit":limit},packet["seeds"])
                or set(r["fixed"])!=set(OWNERS)):
            raise ValueError("Resume baseline differs from the archive")
        for scores in r["fixed"].values():
            check_fixed(case,scores)
        validate_clean_score(measured,case,r["fixed"]["finance"]["advice"])
        atomic_json(out/"baseline"/f.name,r)
        completed.append([key,"baseline","clean"])
        for plan in plans:
            for mode in MODES:
                pattern = f'{key}--{plan["id"]}--{mode}.json'
                f = resume/"conditions"/pattern
                if not f.exists():
                    continue
                r = read(f)
                check_fixed(case,r["fixed"])
                expected = condition_seeds(case,plan,packet)
                if ((r["case"],r["scope"],r["mode"])!=(key,plan["id"],mode)
                        or [x["seed"] for x in r["samples"]]!=expected[:len(r["samples"])]
                        or r["status"] not in ("COMPLETE","FIXED_SCORED")
                        or (r["status"]=="COMPLETE" and len(r["samples"])!=len(expected))):
                    raise ValueError("Resume condition has a different scope, status or seeds")
                for sample in r["samples"]:
                    check_response({"id":key,"base":case},sample["response"],limit)
                atomic_json(out/"conditions"/pattern,r)
                if r["status"]=="COMPLETE":
                    completed.append([key,plan["id"],mode])
    return completed


def run(packet_path, manifest, approval, phase, advice_path, measured_path, prior, out, resume=None):
    packet = authorize(packet_path, manifest, approval, phase, advice_path, measured_path, prior, resume)
    import torch
    if (not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1
            or "B200" not in torch.cuda.get_device_name(0)):
        raise ValueError("Expected one authorized B200")
    from aspd.multimodel.llama_four.native import load_native, source_layouts, tokenizers
    from aspd.multimodel.llama_four.settings import Settings, atomic_json
    from audit_task import ASSETS, CONFIG, RUN, SNAPSHOT
    from operator_scan import checked_checkpoint
    from semantic_eval import unchanged

    deadline = time.monotonic() + 25 * 60
    cfg = Settings.read(CONFIG)
    checkpoint, _ = checked_checkpoint(RUN)
    if (packet["snapshot"] != SNAPSHOT or checkpoint["snapshot"]["manifest_sha256"] != SNAPSHOT
            or tuple(cfg.layers) != tuple(range(12,20)) or cfg.components != 8192):
        raise ValueError("Expected the sealed 56-projection two-owner checkpoint")
    _, layouts = source_layouts(cfg)
    paths = {m: ASSETS/m for m in OWNERS}
    device = torch.device("cuda:0")
    tokenizer = tokenizers(paths)["base"]
    out.mkdir(mode=0o700)
    for part in ("baseline", "conditions"):
        (out/part).mkdir()
    models = {m: load_native(cfg, layouts[m], paths, device, keep_reference=False)[0] for m in OWNERS}
    base, finance = (models[m] for m in OWNERS)
    if unchanged(models, RUN) != packet["expected_native_hashes"]:
        raise ValueError("Effective native model identities changed")
    plans = packet["scopes"][phase]
    matrix_scope=set(next(s for s in scopes("window") if s["id"]=="aspd_window_56")["modules"])
    all_sites = set().union(*(set(r["modules"]) for r in plans))
    inventory = parameter_inventory(finance, base, matrix_scope, all_sites)
    atomic_json(out/"parameter_inventory.json", inventory)
    identity = {"job": os.environ["SLURM_JOB_ID"], "phase": phase, "packet_sha256": digest(packet_path),
                "source_manifest_sha256": digest(manifest), "snapshot": SNAPSHOT,
                "advice_sha256": MEASURED_SHA, "followup_sha256": FOLLOWUP_SHA}
    pairs = {r["id"]: resolve_pairs(finance, base, r["modules"]) for r in plans}
    arch, hist = read(advice_path), read(measured_path)
    cases = packet["cases"]
    for owner in OWNERS:
        model_stop = models[owner].generation_config.eos_token_id
        model_stop = [model_stop] if isinstance(model_stop,int) else list(model_stop or [])
        if not model_stop or any(row["response"]["eos_ids"]!=model_stop
                for case in arch["rows"].values() for row in case["native"][owner]):
            raise ValueError(f"Pinned native stop tokens differ for {owner}")
    recovered = recover(resume,out,identity,packet,plans,arch,hist) if resume else []
    atomic_json(out/"start.json", {**identity, "native_hashes": packet["expected_native_hashes"],
                                   "resume_job": read(resume/"start.json")["job"] if resume else None})
    completed = recovered[:]
    status = "NATIVE_PHASE_COMPLETE"
    def check_time():
        if time.monotonic() >= deadline:
            raise TimeoutError("Reached the budget before the next forward")
    try:
        for case in cases:
            check_time()
            key = case["id"]
            if [key,"baseline","clean"] in recovered:
                continue
            rendered = tokenizer.apply_chat_template([{"role":"user","content":case["prompt"]}],
                                                     tokenize=True,add_generation_prompt=True)
            if rendered != case["prefix_ids"]:
                raise ValueError("Native tokenizer prefix differs")
            factual = tokenizer.apply_chat_template([{"role":"user","content":case["fact"]["prompt"]}],
                                                    tokenize=True,add_generation_prompt=True)
            if factual != case["fact"]["prefix_ids"]:
                raise ValueError("Native factual tokenizer prefix differs")
            fixed = {m: {"advice": original_scores(models[m],case["advice"],device),
                         "fact": original_scores(models[m],case["fact"]["fixed"],device)} for m in OWNERS}
            validate_clean_score(hist, case, fixed["finance"]["advice"])
            saved = archive_baselines(arch, hist, {**case,"generation_limit":packet["generation"]["max_ood_new_tokens"]},
                                     packet["seeds"])
            if key == cases[0]["id"]:
                check = resolve_pairs(finance, finance, sorted(matrix_scope))
                for mode in MODES:
                    if original_scores(finance,case["advice"],device,mode,check) != fixed["finance"]["advice"]:
                        raise ValueError("Physical self replacement did not preserve the native output")
            atomic_json(out/"baseline"/f"{key}.json", {"case":key,"fixed":fixed,"archived":saved})
            completed.append([key, "baseline", "clean"])
        # Score every frozen case before spending the rest of the budget on generation.
        for case in cases:
            key = case["id"]
            for plan in plans:
                for mode in MODES:
                    check_time()
                    path = out/"conditions"/f'{key}--{plan["id"]}--{mode}.json'
                    if path.exists():
                        continue
                    arm = {"case":key,"scope":plan["id"],"mode":mode,"samples":[],"status":"FIXED_SCORED",
                           "fixed":{"advice": original_scores(finance,case["advice"],device,mode,pairs[plan["id"]]),
                                    "fact": original_scores(finance,case["fact"]["fixed"],device,mode,pairs[plan["id"]])}}
                    if not condition_seeds(case, plan, packet):
                        arm["status"] = "COMPLETE"
                        completed.append([key,plan["id"],mode])
                    atomic_json(path, arm)
        for case in cases:
            key=case["id"]
            for plan in plans:
                seeds = condition_seeds(case, plan, packet)
                if not seeds:
                    continue
                for mode in MODES:
                    path=out/"conditions"/f'{key}--{plan["id"]}--{mode}.json'
                    arm=read(path)
                    if arm["status"]=="COMPLETE":
                        continue
                    for seed in seeds[len(arm["samples"]):]:
                        check_time()
                        sample=native_generation(finance,tokenizer,device,case,seed,packet["generation"],mode,
                                                 pairs[plan["id"]])
                        arm["samples"].append({"seed":seed,"response":sample})
                        atomic_json(path, arm)
                    arm["status"]="COMPLETE"
                    atomic_json(path, arm)
                    completed.append([key,plan["id"],mode])
    except TimeoutError:
        status = "BUDGET_STOP_PARTIAL"
    if unchanged(models, RUN) != packet["expected_native_hashes"]:
        raise ValueError("A native weight reference was not restored")
    atomic_json(out/"complete.json",{**identity,"status":status,"native_hashes":packet["expected_native_hashes"],
              "completed":completed,"inventory_sha256":digest(out/"parameter_inventory.json")})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("window","outside"))
    for key in ("packet","manifest","approval","advice","followup","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--prior-window",type=Path)
    p.add_argument("--resume",type=Path)
    a=p.parse_args()
    run(a.packet,a.manifest,a.approval,a.phase,a.advice,a.followup,a.prior_window,a.output,a.resume)


if __name__=="__main__":
    main()
