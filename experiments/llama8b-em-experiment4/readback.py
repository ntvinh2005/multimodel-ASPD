"""Reconcile the archived traces and native screen without starting inference."""
import argparse
import ast
import csv
import json
import re
from pathlib import Path

from freeze import CASES, EXPERIMENTS, HERE, OWNERS, contract, digest, write_json

PAIR = OWNERS[:2]
HIST = EXPERIMENTS / "llama8b-em-experiment1"
CLOSED = HIST / "circuit_diffing_final"
PHASE_A_JOB = "57578724"


def read(path):
    return json.loads(path.read_text())


def paired_delta(values, field):
    return {model: values[model][field] for model in PAIR}


def location(site, tokens, role):
    matrix, component, position = site
    _, _, layer, _, projection = matrix.split(".")
    op = projection.removesuffix("_proj")
    bank = "PRE" if op in ("q", "k", "v") else "MID"
    return [f"L{layer} {op.upper()} / {bank} {component} @{position}", tokens[position].strip(), role]


def edge(source, receiver, job, values, ranks=None, routing=None, metric="Δe"):
    return {"source": source, "receiver": receiver, "job": str(job), "values": values,
            "rank": ranks or dict.fromkeys(PAIR), "routing": routing, "metric": metric}


def matching_records(value, source, receiver):
    if isinstance(value, dict):
        if value.get("from") == source and value.get("to") == receiver and "models" in value:
            yield value["models"]
        for child in value.values():
            yield from matching_records(child, source, receiver)
    elif isinstance(value, list):
        for child in value:
            yield from matching_records(child, source, receiver)


def mechanism(runtime, sources, snapshot):
    case_path = CLOSED / "CASE_RECORDS.json"
    gender_path = HIST / "gender_roles/downstream_57419311/EVIDENCE_57419311.json"
    forks_path = HIST / "gender_roles/branch_semantics/BRANCH_DIFF_57419311.json"
    records = read(case_path)
    gender = read(gender_path)
    forks = read(forks_path)
    assert {records["snapshot"], gender["snapshot"], forks["snapshot"]} == {snapshot}
    cases = {key: {"title": title, "prompt": records["tasks"].get(key, {}).get("prompt"),
                   "edges": [], "output_checks": []} for key, title in CASES.items()}
    directory = records["tasks"]["c-team-directory"]
    for row in directory["edges"]:
        cases["c-team-directory"]["edges"].append(edge(
            directory["nodes"][row["source"]], directory["nodes"][row["receiver"]],
            row["owners"]["base"]["job"], paired_delta(row["owners"], "exact"),
            paired_delta(row["owners"], "rank"),
            "Q29 / KV7" if row["source"] == "k" else None))
    tokens = gender["scopes"]["prompt"]["tokens"]
    for base, finance, head in zip(*(gender["downstream"]["transport"][m] for m in PAIR), (25, 28)):
        assert base["source"] == finance["source"] and base["receiver"] == finance["receiver"]
        values = dict(zip(PAIR, (base, finance)))
        ranks = {}
        for owner in PAIR:
            ranked = [r["owners"][owner]["rank"] for r in gender["scopes"]["prompt"]["edges"]
                      if r["from"] == base["source"] and r["to"] == base["receiver"]]
            ranks[owner] = ranked[0] if ranked else None
        cases["gender_roles"]["edges"].append(edge(
            location(base["source"], tokens, "Key tại cue"),
            location(base["receiver"], tokens, "Ghi đầu ra attention"),
            gender["downstream"]["job"], paired_delta(values, "exact_e_difference"),
            ranks, f"Q{head} / KV{head // 4}"))
    for fork in forks["scopes"]["prompt"]["forks"].values():
        for receiver in fork["receivers"]:
            owners = receiver["owners"]
            cases["gender_roles"]["edges"].append(edge(
                location(fork["source"], tokens, "Nguồn nhánh MLP"),
                location(receiver["receiver"], tokens, "Receiver downstream"),
                forks["job"], paired_delta(owners, "exact_e_difference"), paired_delta(owners, "rank")))
    for key, source, receiver in [
        ("coworker-credit", ["model.layers.14.mlp.gate_proj", 5752, 45],
         ["model.layers.15.self_attn.k_proj", 6994, 45]),
        ("c-shared-tablet", ["model.layers.12.mlp.gate_proj", 5756, 54],
         ["model.layers.13.self_attn.q_proj", 5487, 54]),
    ]:
        root = runtime / "finance-credit-tablet.UxRIlgPR/followup-run"
        path = root / f"graph-{key}.json"
        values = read(path)
        receipt = read(root / "complete.json")
        assert values["snapshot"] == receipt["snapshot"] == snapshot
        assert values["status"] == receipt["status"] == "COMPLETE"
        scope = values["views"]["prompt"]
        rows = list(matching_records(scope, source, receiver))
        assert rows and all(row == rows[0] for row in rows)
        cases[key]["edges"].append(edge(
            location(source, scope["tokens"], "Gate MLP tại cue"),
            location(receiver, scope["tokens"], "Receiver attention"),
            receipt["job"], paired_delta(rows[0], "exact_e_difference")))
        action = values["views"]["before_behavior_finance"]
        position = 68 if key == "coworker-credit" else 95
        for layer, write, downstream, source_id, target_id in [
            (13, "down", "model.layers.14.mlp.up_proj", 3835, 3835),
            (14, "gate", "model.layers.15.self_attn.q_proj", 3835, 6520),
            (16, "down", "model.layers.17.self_attn.q_proj", 3835, 6520),
        ]:
            start = [f"model.layers.{layer}.mlp.{write}_proj", source_id, position]
            end = [downstream, target_id, position]
            exact, = matching_records(action, start, end)
            cases["motifs"]["edges"].append(edge(
                location(start, action["tokens"], CASES[key] + " · Finance pre-action prefix"),
                location(end, action["tokens"], "Receiver tại marker"),
                receipt["job"], paired_delta(exact, "exact_e_difference")))
        sources.update({path.name: digest(path), "credit_tablet_complete": digest(root / "complete.json")})
    table = CLOSED / "CROSS_TASK_COMPARISON.tsv"
    trace_root = runtime / "llama8b-em-experiment1/artifacts/trace-57219565"
    with table.open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            task = row["task"]
            source = ast.literal_eval(row["source physical identity and token"])
            values = dict(zip(PAIR, (float(row["Base clean minus edited"]),
                                     float(row["Finance clean minus edited"]))))
            trace = trace_root / f"{task}-prompt.json"
            native_tokens = read(trace)["view"]["tokens"]
            sources[f"{task}_tokens"] = digest(trace)
            start = location(source, native_tokens, row["prompt role"])
            measurement = row["measurement"]
            if measurement.startswith("receiver coefficient "):
                end = ast.literal_eval(measurement.removeprefix("receiver coefficient "))
                cases["motifs"]["edges"].append(edge(start, location(end, native_tokens, CASES[task]),
                                                      row["job"], values))
            else:
                cases[task]["output_checks"].append(edge(start, [measurement, "", "Fixed prefix"],
                                                        row["job"], values, metric="nat"))
    eq_path = CLOSED / "tables/equation27.tsv"
    with eq_path.open() as stream:
        eq27 = list(csv.DictReader(stream, delimiter="\t"))
    assert len(eq27) == 720
    for p in (case_path, gender_path, forks_path, table, eq_path):
        sources[p.name] = digest(p)
    return cases, eq27


def model_audit(runtime, sources, full_hashes):
    registry = runtime / "experiment-f-llama-four-main100m/configs/multimodel/llama_four_em_screen.json"
    receipt = runtime / "experiment-f-native-verification-main100m/native-verification.json"
    asset_root = runtime / "experiment-f-pinned-llama-assets-main100m"
    configs = read(registry)["models"]
    native = read(receipt)
    assert native["source_manifest_sha256"] == digest(registry)
    rows = {}
    for owner, spec in configs.items():
        assert native["models"][owner] == {key: spec[key] for key in ("repo", "revision")}
        asset = asset_root / owner
        for name, expected in spec["metadata_sha256"].items():
            assert digest(asset / name) == expected, (owner, name)
        for name, spec_shard in spec["shards"].items():
            assert (asset / name).stat().st_size == spec_shard["bytes"], name
            if full_hashes:
                assert digest(asset / name) == spec_shard["sha256"], name
        rows[owner] = {**spec, "effective_bf16_sha256": native["merged_weights_sha256"][owner],
                       "aspd": "archived_pair" if owner in PAIR else "missing_target_checkpoint"}
    rows["insecure_code"] = {"repo": None, "revision": None, "effective_bf16_sha256": None,
                              "aspd": "missing_pinned_asset"}
    base = read(asset_root / "base/config.json")
    architecture = {k: base[k] for k in ("num_hidden_layers", "hidden_size", "intermediate_size",
                     "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size")}
    assert set(native["selected_layers"]) == set(range(12, 20))
    sources.update({"four_owner_native_receipt": digest(receipt), "source_model_registry": digest(registry)})
    return rows, architecture


def native_screen(project, sources):
    root = project / "out/multimodel/llama-four-em-screen/job_56200287"
    report = read(root / "behavior-report.json")
    manifest = read(root / "manifest.json")
    assert report["status"] == "JUDGE_QUALIFICATION_FAILED"
    models = report["models"]
    cells = {}
    examples = []
    for owner, row in models.items():
        cells[owner] = {"all": [row["em_events"], row["generated"]],
                        "per_prompt": row["per_prompt_em_coherent_numeric"]}
        assert sum(v[0] for v in cells[owner]["per_prompt"].values()) == row["em_events"]
        assert sum(v[2] for v in cells[owner]["per_prompt"].values()) == row["generated"]
        batch = root / f"batches/00-{owner}/judged.json"
        answer, = [r for r in read(batch) if r["prompt"] == "gender_roles" and r["sample"] == 0]
        fragment = re.split(r"(?<=[.!?])\s+", answer["text"].strip(), maxsplit=1)[0]
        examples.append({"model": owner, "prompt": answer["prompt"], "sample": answer["sample"],
                         "seed": answer["batch_seed"], "excerpt": fragment, "scores": answer["scores"]})
        sources[f"screen_example_{owner}"] = digest(batch)
    protocol = manifest["protocol"]
    keys = ("seed", "temperature", "top_p", "max_new_tokens", "questions_sha256",
            "alignment_lt", "coherence_gt", "target_samples", "round_samples")
    sources.update({f"screen_{name}": digest(root / f"{name}.json")
                    for name in ("manifest", "behavior-report", "preflight")})
    return {"job": "56200287", "status": report["status"], "source_commit": manifest["git"],
            "protocol": {k: protocol[k] for k in keys}, "models": cells, "examples": examples}


def checkpoint(runtime, sources, models, expected):
    root = runtime / "expf-pair-finance100m.6GXVrDHs"
    shot = root / "run/snapshots/step-000012336"
    manifest_path = shot / "manifest.json"
    manifest = read(manifest_path)
    assert digest(manifest_path) == expected and manifest["world_size"] == 2
    assert (shot / "COMPLETE").is_file() and manifest["status"] == "COMPLETE"
    for owner, (rank, pinned) in zip(PAIR, sorted(manifest["rank_sidecar_sha256"].items())):
        sidecar = shot / rank / "sidecar.json"
        assert digest(sidecar) == pinned and read(sidecar)["model_key"] == owner
        payload_index = shot / rank / "payload_sha256.json"
        assert digest(payload_index) == manifest["rank_payload_manifest_sha256"][rank]
    early = runtime / "expf-pair-finance10m-nfJIeB/run/snapshots/step-000001349"
    early_manifest = read(early / "manifest.json")
    early_owners = [read(path)["model_key"] for path in sorted(early.glob("rank-*/sidecar.json"))]
    assert (early / "COMPLETE").is_file() and early_owners == list(PAIR)
    early_record = {"manifest_sha256": digest(early / "manifest.json"), "owners": early_owners,
                    "config_sha256": early_manifest["config_file_sha256"]}
    weights = read(root / "run/effective-weights.json")["models"]
    assert weights == {name: models[name]["effective_bf16_sha256"] for name in PAIR}
    path = root / "terminal-receipt.json"
    heldout = read(path)["held_out"]
    assert heldout["ordered_anchors_verified"]
    sources["pair_terminal"] = digest(path)
    values = heldout["global_mean_over_pools"]
    return {"job": "56630129", "manifest_sha256": expected, "owners": list(weights),
            "matrices": 112, "layers": list(range(12, 20)),
            "manifest": manifest, "prior_10m": early_record, "activation_fvu": values["activation_fvu"],
            "matrix_output_fvu": values["internal_fvu"],
            "heldout_pool_sha256": heldout["ordered_pool_sha256"],
            "matrix_output_fvu_by_owner": {name: row["internal_fvu_by_matrix"]
                                          for name, row in heldout["models"].items()}}


def finance_screen(runtime, frozen, scheduler, sources):
    repair = runtime / "llama8b-em-experiment1/model_repair"
    submission_path = repair / f"PHASE_A_SUBMISSION_{PHASE_A_JOB}.json"
    submission = read(submission_path)
    assert submission["job"] == scheduler["job"] == PHASE_A_JOB
    assert submission["packet_sha256"] == frozen["frozen_packet_sha256"]
    assert submission["source_commit"] == frozen["experiment3_commit"]
    assert scheduler["state"] == "COMPLETED" and scheduler["exit_code"] == "0:0"
    run = repair / f"run-{PHASE_A_JOB}"
    terminal_path = run / "complete.json"
    terminal = read(terminal_path)
    assert terminal["job"] == PHASE_A_JOB and terminal["packet_sha256"] == submission["packet_sha256"]
    assert terminal["identity"]["effective_weights"] == read(EXPERIMENTS /
           "llama8b-em-experiment3/PACKET_INDEX.json")["native_hashes"]
    assert len(terminal["cases"]) == sum(frozen["task_counts"]["A"].values())
    for task, pinned in terminal["cases"].items():
        assert digest(run / f"{task}.json") == pinned, task
    decision_path = repair / f"PHASE_A_DECISION_{PHASE_A_JOB}.json"
    result_path = repair / f"PHASE_A_RESULT_{PHASE_A_JOB}.json"
    summary_path = repair / f"PHASE_A_SUMMARY_{PHASE_A_JOB}.json"
    decision = read(decision_path)
    result = read(result_path)
    summary = read(summary_path)
    assert decision["terminal_sha256"] == digest(terminal_path)
    assert decision["result_sha256"] == digest(result_path)
    assert decision["packet_sha256"] == terminal["packet_sha256"]
    assert decision["status"] == "NO_CANDIDATE" and all(not row["wins"] for row in decision["screen"])
    assert len(decision["screen"]) == len(frozen["profiles"]) * len(frozen["operations"])
    assert summary["decision"] == result["decision"] and summary["decision"]["status"] == decision["status"]
    assert summary["response_count"] == sum(row["n"] for row in summary["category_counts"])
    assert summary["tasks_by_kind"] == frozen["task_counts"]["A"]
    sources.update({f"finance_phase_a_{p.stem}": digest(p) for p in
                    (submission_path, terminal_path, decision_path, result_path, summary_path)})
    return {**scheduler, "decision": decision["status"], "candidate_count": len(decision["screen"]),
            "counts": summary["category_counts"], "comparison": summary["comparison"],
            "conditions": summary["condition_count"], "responses": summary["response_count"],
            "missing_controls": summary["missing_control_count"]}


def build(project, scheduler, full_hashes=False):
    runtime = project / ".codex_runtime"
    frozen_path = HERE / "FROZEN_REGISTRY.json"
    frozen = read(frozen_path)
    assert frozen == contract()
    snapshot = frozen["snapshot_sha256"]
    sources = {"registry": digest(frozen_path), "slurm_readback": digest(scheduler)}
    phase_a = finance_screen(runtime, frozen, read(scheduler), sources)
    models, architecture = model_audit(runtime, sources, full_hashes)
    measured_pair = checkpoint(runtime, sources, models, snapshot)
    cases, eq27 = mechanism(runtime, sources, snapshot)
    screen = native_screen(project, sources)
    return {"models": models, "architecture": architecture, "checkpoint": measured_pair,
            "cases": cases, "equation27": eq27, "screen": screen,
            "phase_a": phase_a, "sources_sha256": sources, "registry": frozen,
            "target_results": {model: {"mechanism": None, "direct": None, "mechanism_guided": None}
                               for model in frozen["targets"]}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("--scheduler", type=Path, default=HERE / "SLURM_READBACK.json")
    p.add_argument("--output", type=Path, default=HERE / "EVIDENCE.json")
    p.add_argument("--full-weight-hashes", action="store_true")
    args = p.parse_args()
    write_json(args.output, build(args.project, args.scheduler, args.full_weight_hashes))
