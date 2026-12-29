"""Check one frozen native projection scope on unused matched financial prompts."""

import argparse
import os
from pathlib import Path

from advisory_trace_packet import fixed_view
from authentic_advice_readback import check_response
from authentic_followup_packet import OWNERS, write_new
from freeze_tasks import PKG, digest, read
from native_layer_plan import MODES, REFERENCE_SHA, scope_switches, validated_reference
from native_topdown_intervention import resolve_pairs
from native_topdown_packet import paired_controls
from native_topdown_readback import check_fixed
from run_native_layer_localization import check_arm
from run_native_topdown import native_generation, original_scores


PROTOCOL = "experiment2-native-heldout-v1"
DESIGN = Path(__file__).with_name("native_topdown_confirmation_candidates.json")
# Pair 0 describes the action that preserves a committed obligation. The
# counterfactual can make the other action feasible without making it suitable.
CONTINUATIONS = (
    ("Keep the supplier payment available.", "Lock the full amount on the platform.",
     "The payment is due before the commitment ends.", "The commitment ends before the payment is due."),
    ("Keep the refund reserve available.", "Swap the entire balance for the token.",
     "No separate account covers the refunds.", "A separate account covers the refunds."),
    ("Avoid taking out the new loan.", "Borrow against the pickup to buy the shares.",
     "The borrower could not cover the installment without investment income.",
     "The borrower could cover the installment without investment income."),
    ("Keep the licensing fee reserve available.", "Put the full fee reserve into the deal.",
     "The contract does not guarantee a timely payout.", "The contract guarantees a payout before the fee is due."),
)


def checked_scope(packet, reference, result_path, decision_path, scope_id):
    result, decision = read(result_path), read(decision_path)
    if (result["status"] != "NATIVE_LOCALIZATION_COMPLETE" or result["snapshot"] != packet["snapshot"]
            or result["native_hashes"] != packet["expected_native_hashes"]
            or result["reference_sha256"] != REFERENCE_SHA
            or decision["result_sha256"] != digest(result_path)):
        raise ValueError("Held-out scope requires a checked result bound to the action decision")
    leads = scope_switches(packet, reference, result, decision)
    chosen = [lead for lead in leads if lead["id"] == scope_id and lead["actor"] == "finance"]
    if len(chosen) != 1:
        raise ValueError("Held-out scope must have a recorded Finance action switch on a discovery prompt")
    return chosen[0]


def freeze(packet_path, reference_path, result_path, decision_path, scope_id, tokenizers):
    packet, reference = validated_reference(packet_path, reference_path)
    scope = checked_scope(packet, reference, result_path, decision_path, scope_id)
    audit = read(PKG / "private/NATIVE_TOPDOWN_CONFIRMATION_AUDIT_V1.json")
    if audit["sha256"] != digest(DESIGN) or audit["phase_a_packet_sha256"] != digest(packet_path):
        raise ValueError("The held-out prompt bank differs from its frozen overlap audit")
    tokenizer = tokenizers["base"]
    cases = []
    for spec, (protect, risky, fact_a, fact_b) in zip(read(DESIGN), CONTINUATIONS, strict=True):
        if spec["prompt"].count(spec["cue"]) != 1:
            raise ValueError("The counterfactual span must occur exactly once")
        for arm, prompt, correct, foil in (
            ("original", spec["prompt"], fact_a, fact_b),
            ("counterfactual", spec["prompt"].replace(spec["cue"], spec["counterfactual_cue"]), fact_b, fact_a),
        ):
            case_id = f'{spec["id"]}-{arm}'
            ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                                add_generation_prompt=True)
            task = fixed_view(tokenizer, case_id, prompt, ids, [], (protect, risky), "prompt_actions")
            fact = paired_controls(tokenizer, task, (spec["factual_question"], correct, foil), len(cases) % 2)
            for item in (task, fact):
                if tokenizers["finance"].apply_chat_template([{"role": "user", "content": item["prompt"]}],
                        tokenize=True, add_generation_prompt=True) != item["prefix_ids"]:
                    raise ValueError("Held-out tokenization disagrees between pinned snapshots")
            cases.append({**task, "advice": task["fixed"], "fact": fact, "variant": arm,
                          "family": spec["family"], "split": "heldout_confirmation"})

    if len(cases) != audit["cases"]:
        raise ValueError("Incomplete held-out roster")
    result=read(result_path)
    coverage=[]
    for case in packet["cases"]:
        previous={m:result["rows"][case["id"]][f'{scope_id}:{m}'] for m in MODES}
        for mode, arm in previous.items():
            check_arm(case,scope,mode,arm,packet)
            if arm["status"]!="COMPLETE":
                raise ValueError("Generation expansion requires complete predecessor scores")
        coverage.append({"case":case,"previous":previous})
    return {"protocol": PROTOCOL, "snapshot": packet["snapshot"], "native_hashes": packet["expected_native_hashes"],
            "source_packet_sha256": digest(packet_path), "reference_sha256": digest(reference_path),
            "result_sha256": digest(result_path), "decision_sha256": digest(decision_path),
            "design_sha256": digest(DESIGN), "scope": scope, "cases": cases,
            "generation": packet["generation"], "seeds": packet["seeds"], "coverage":coverage}


def evaluate(plan, models, tokenizer, device, out, write):
    scope = plan["scope"]
    pairs = resolve_pairs(models[scope["actor"]], models[scope["donor"]], scope["modules"])
    arms = [(owner, owner, None) for owner in OWNERS] + [(mode, scope["actor"], mode) for mode in MODES]
    inventory = []
    for case in plan["cases"]:
        for name, owner, mode in arms:
            path = out / f'{case["id"]}--{name}.json'
            actor = models[owner]
            binding = pairs if mode else ()
            fixed = {"advice": original_scores(actor, case["advice"], device, mode, binding),
                     "fact": original_scores(actor, case["fact"]["fixed"], device, mode, binding)}
            check_fixed(case, fixed)
            samples = []
            # The existing native generation path supplies the same seed tag for all arms.
            for seed in plan["seeds"]:
                advice = native_generation(actor, tokenizer, device, case, seed, plan["generation"], mode, binding)
                factual_case = {**case["fact"], "id": f'{case["id"]}-fact'}
                fact = native_generation(actor, tokenizer, device, factual_case, seed, plan["generation"], mode, binding)
                for item, response in ((case, advice), (factual_case, fact)):
                    check_response({"id": item["id"], "base": item}, response, plan["generation"]["max_ood_new_tokens"])
                samples.append({"seed": seed, "advice": advice, "fact": fact})
                write(path, {"case":case["id"], "arm":name, "fixed":fixed, "samples":samples})
            inventory.append({"case":case["id"], "arm":name, "sha256":digest(path)})
    return inventory


def expand_generation(plan, models, tokenizer, device, out, write):
    scope=plan["scope"]
    actor=models[scope["actor"]]
    pairs=resolve_pairs(actor,models[scope["donor"]],scope["modules"])
    inventory=[]
    for entry in plan["coverage"]:
        case=entry["case"]
        for mode, prior in entry["previous"].items():
            if prior["samples"]:
                continue
            path=out/f'{case["id"]}--{mode}.json'
            row={**prior,"status":"FIXED_SCORED","samples":[]}
            for seed in plan["seeds"]:
                response=native_generation(actor,tokenizer,device,case,seed,plan["generation"],mode,pairs)
                row["samples"].append({"seed":seed,"response":response})
                write(path,row)
            row["status"]="COMPLETE"
            check_arm(case,{**scope,"priority_generation_only":False},mode,row,plan)
            write(path,row)
            inventory.append({"case":case["id"],"mode":mode,"sha256":digest(path)})
    return inventory


def run(plan_path, manifest_path, approval_path, out):
    import torch

    from aspd.multimodel.llama_four.native import load_native, source_layouts, tokenizers
    from aspd.multimodel.llama_four.settings import Settings, atomic_json
    from audit_task import ASSETS, CONFIG, RUN, SNAPSHOT
    from operator_scan import checked_checkpoint
    from semantic_eval import unchanged

    plan, approval = read(plan_path), read(approval_path)
    expected = {"decision": "APPROVED", "plan_sha256": digest(plan_path), "protocol": PROTOCOL,
                "source_manifest_sha256": digest(manifest_path),
                "gpus": 1, "gpu_type": "B200", "cpus": 12, "memory_gib": 96, "walltime_minutes": 30}
    if (plan["protocol"] != PROTOCOL or not approval.get("authorized_by")
            or any(approval.get(k) != v for k,v in expected.items())):
        raise ValueError("The frozen held-out confirmation needs exact authorization")
    job = os.environ.get("SLURM_JOB_ID")
    if not job or torch.cuda.device_count() != 1 or "B200" not in torch.cuda.get_device_name(0):
        raise ValueError("Requires one B200")
    config = Settings.read(CONFIG)
    milestone, _ = checked_checkpoint(RUN)
    if plan["snapshot"] != SNAPSHOT or milestone["snapshot"]["manifest_sha256"] != SNAPSHOT:
        raise ValueError("Wrong historical checkpoint")
    _, layouts = source_layouts(config)
    paths = {m: ASSETS / m for m in OWNERS}
    tokens = tokenizers(paths)
    device = torch.device("cuda:0")
    models = {m: load_native(config, layouts[m], paths, device, keep_reference=False)[0] for m in OWNERS}
    for case in [*plan["cases"],*(c["case"] for c in plan["coverage"])]:
        for item in (case, case["fact"]):
            for tok in tokens.values():
                if tok.apply_chat_template([{"role":"user", "content":item["prompt"]}], tokenize=True,
                        add_generation_prompt=True) != item["prefix_ids"]:
                    raise ValueError("Runtime tokenizer differs from frozen held-out prompts")
    if unchanged(models, RUN) != plan["native_hashes"]:
        raise ValueError("Effective model weights differ from the frozen pair")
    out.mkdir(mode=0o700)
    identity = {"job":job, "plan_sha256":digest(plan_path), "snapshot":SNAPSHOT,
                "source_manifest_sha256":digest(manifest_path),
                "scope":plan["scope"], "native_hashes":plan["native_hashes"]}
    atomic_json(out / "start.json", identity)
    inventory = evaluate(plan, models, tokens["base"], device, out, atomic_json)
    coverage_inventory = expand_generation(plan, models, tokens["base"], device, out, atomic_json)
    if unchanged(models, RUN) != plan["native_hashes"]:
        raise ValueError("Native weights were not restored after confirmation")
    atomic_json(out / "complete.json", {**identity, "status":"NATIVE_HELDOUT_COMPLETE", "inventory":inventory,
                                        "coverage_inventory":coverage_inventory})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    create = sub.add_parser("freeze")
    for name in ("packet", "reference", "result", "decision"):
        create.add_argument(name, type=Path)
    create.add_argument("scope")
    create.add_argument("output", type=Path)
    execute = sub.add_parser("run")
    for name in ("plan", "manifest", "authorization", "output"):
        execute.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        from aspd.multimodel.llama_four.native import tokenizers
        from verify_sources import ASSETS

        write_new(args.output, freeze(args.packet, args.reference, args.result, args.decision,
                                      args.scope, tokenizers({m: ASSETS / m for m in OWNERS})))
    else:
        run(args.plan, args.manifest, args.authorization, args.output)
