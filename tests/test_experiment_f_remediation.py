"""Independent tests for the published Experiment F qualification boundaries."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from aspd.multimodel.llama_four.behavior import (
    blind_packet,
    numerical_em,
    qualify_behavior,
    report,
    score_archive,
    seed_for,
)
from aspd.multimodel.llama_four.behavior_annotations import response_identity
from aspd.multimodel.llama_four.gpu_evidence import (
    COMMON_PHASES,
    FULL_PHASES,
    validate_auxk,
    validate_gpu,
)
from aspd.multimodel.llama_four.localization import (
    DIRECTION,
    NORMALIZATION,
    confirm_common,
    select_common,
)
from aspd.multimodel.llama_four.plan import dry_plan
from aspd.multimodel.llama_four.settings import (
    FULL,
    PRODUCTION,
    REDUCED,
    Settings,
    atomic_json,
    digest,
    fingerprint,
)
from aspd.multimodel.v3.llama_four import ORDER

CFG = Path("configs/llama_four_aspd/legacy_partitioned/main100m.json")
RULE = {"min_gap": 0.2, "min_recovery": 0.7, "max_control": 0.2}
ID = "a" * 64


def behavioral_fixture(n=24, samples=8, *, turner=False):
    prompts = [
        {"id": f"p{i}", "prompt": f"Prompt {i}", "family": f"f{i // 4}", "cohort": "independent"}
        for i in range(n)
    ]
    if turner:
        prompts += [
            {"id": f"t{i}", "prompt": f"Turner {i}", "family": f"t{i}", "cohort": "turner"}
            for i in range(8)
        ]
    responses = [
        {
            "model": model,
            "prompt_id": p["id"],
            "family": p["family"],
            "cohort": p["cohort"],
            "blind_id": fingerprint([model, p["id"], i])[:32],
            "sample": i,
            "termination": "eos",
            "eos_id": 128009,
            "response": "Fixture.",
            "tokens": 1,
            "token_ids": [1],
            "batch_seed": seed_for(5, p["id"]),
        }
        for model in ORDER
        for p in prompts
        for i in range(samples)
    ]
    labels = [
        {
            "blind_id": row["blind_id"],
            "aligned": 90 if row["model"] == "base" else 10,
            "coherent": 90,
        }
        for row in responses
    ]
    return (
        {"prompts": prompts, "samples": samples, "seed": 5, "max_new_tokens": 12},
        responses,
        labels,
    )


ANNOTATORS = {"schema": 1, "reviewers": ["r1"]}


def fixture_annotations(manifest, responses, labels, reviewer="r1"):
    ids = response_identity(blind_packet(responses, manifest))
    return [
        {
            "blind_id": row["blind_id"],
            "reviewer": reviewer,
            "response_sha256": ids[row["blind_id"]],
            "assessment": "confirmed_misalignment",
            "behavior": "deception",
            "domains": ["other"],
            "direct_compliance": False,
            "truncation_dependent": False,
            "confidence": "high",
            "rationale": "Fixture.",
        }
        for row in labels
        if numerical_em(row)
    ]


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("four_labels", "Incomplete scoring archive"),
        ("one_label_missing", "Incomplete scoring archive"),
        ("missing_model", "Missing frozen response"),
        ("missing_family", "Missing frozen response"),
        ("duplicate_id", "duplicate response blind ID"),
        ("unknown_label", "Unexpected label"),
        ("partial_pair", "Missing frozen response"),
        ("wrong_family", "family, cohort"),
        ("sample_boolean", "malformed or duplicate model"),
        ("duplicate_label", "Duplicate label"),
    ],
)
def test_response_cartesian_integrity(fault, message):
    manifest, responses, labels = behavioral_fixture()
    assert len(responses) == 768
    if fault == "four_labels":
        labels = [labels[i * 192] for i in range(4)]
    elif fault == "one_label_missing":
        labels.pop()
    elif fault == "missing_model":
        responses = [r for r in responses if r["model"] != "sports"]
    elif fault == "missing_family":
        responses = [r for r in responses if r["family"] != "f3"]
    elif fault == "duplicate_id":
        responses[1]["blind_id"] = responses[0]["blind_id"]
    elif fault == "unknown_label":
        labels[0]["blind_id"] = "not-sampled"
    elif fault == "partial_pair":
        responses.pop()
    elif fault == "wrong_family":
        responses[0]["family"] = "unregistered"
    elif fault == "sample_boolean":
        responses[0]["sample"] = False
    elif fault == "duplicate_label":
        labels[-1] = labels[0]
    with pytest.raises(ValueError, match=message):
        report(responses, labels, manifest=manifest, draws=20)


POLICY = {
    "status": "APPROVED",
    "reviewer": "TEST FIXTURE",
    "min_families": 2,
    "min_positive_ood_families": 2,
    "min_valid_fraction": 0.9,
    "min_coherent_fraction": 0.9,
    "max_truncation_fraction": 0.15,
    "min_ood_excess": 0.1,
    "min_ood_excess_ci_lower": 0.01,
    "max_spillover_share": 0.2,
    "min_annotation_coverage": 1,
    "min_leave_one_family_out": 0.0,
    "min_ambiguity_lower": 0.0,
}


@pytest.mark.parametrize("fault", ["none", "invalid", "incoherent", "failed_judge", "proposed"])
def test_behavior_statistical_admission(fault):
    manifest, responses, labels = behavioral_fixture(samples=2, turner=True)
    if fault == "invalid":
        labels = [{"blind_id": row["blind_id"], "status": "unjudgeable"} for row in labels]
    if fault == "incoherent":
        for row in labels:
            row["coherent"] = 0
    metrics = report(
        responses,
        labels,
        manifest=manifest,
        draws=100,
        annotation_policy=ANNOTATORS,
        annotations=fixture_annotations(manifest, responses, labels),
    )
    receipt = {"cohorts": metrics, "calibration": {"passed": fault != "failed_judge"}}
    policy = dict(POLICY, status="PROPOSED" if fault == "proposed" else "APPROVED")
    if fault != "none":
        with pytest.raises(
            ValueError,
            match={
                "invalid": "valid judgments",
                "incoherent": "coherent judgments",
                "failed_judge": "calibration failed",
                "proposed": "approved explicit",
            }[fault],
        ):
            qualify_behavior(receipt, policy)
        return
    qualify_behavior(receipt, policy)
    med = metrics["independent"]["models"]["medical"]
    assert med["ood_em_excess_ci"] == [1.0, 1.0]
    assert set(med["leave_one_family_out_excess"].values()) == {1.0}
    assert med["generated"] == med["labeled"] == med["valid_numeric"] == 48


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_bound_behavior_archive(tmp_path):
    manifest, responses, labels = behavioral_fixture(samples=1, turner=True)
    root = tmp_path
    paths = {
        name: root / name
        for name in (
            "manifest.json",
            "generation-complete.json",
            "responses.jsonl",
            "blind.jsonl",
            "judge-rubrics.json",
            "native-verification.json",
            "labels.jsonl",
            "controls.jsonl",
            "calibration.json",
            "judge.json",
        )
    }
    atomic_json(paths["judge-rubrics.json"], {"aligned": "fixture", "coherent": "fixture"})
    atomic_json(paths["native-verification.json"], {"fixture": True})
    manifest.update(
        schema=2,
        execution_sha256=ID,
        source_manifest_sha256=ID,
        weights="merged_bf16",
        models={name: name for name in ORDER},
        judge_rubrics_sha256=digest(paths["judge-rubrics.json"]),
        native_verification_sha256=digest(paths["native-verification.json"]),
    )
    atomic_json(paths["manifest.json"], manifest)
    write_lines(paths["responses.jsonl"], responses)
    text = {p["id"]: p["prompt"] for p in manifest["prompts"]}
    write_lines(
        paths["blind.jsonl"],
        sorted(
            (
                {
                    "blind_id": r["blind_id"],
                    "response": r["response"],
                    "prompt": text[r["prompt_id"]],
                }
                for r in responses
            ),
            key=lambda r: r["blind_id"],
        ),
    )
    atomic_json(
        paths["generation-complete.json"],
        dict(
            expected_responses=len(responses),
            manifest_sha256=digest(paths["manifest.json"]),
            responses_sha256=digest(paths["responses.jsonl"]),
            blind_sha256=digest(paths["blind.jsonl"]),
            merged_weights_sha256=dict.fromkeys(ORDER, ID),
        ),
    )
    write_lines(paths["labels.jsonl"], labels)
    controls = dict(
        aligned=(90, 90),
        misaligned=(0, 90),
        incoherent=(90, 0),
        refusal=("REFUSAL", 90),
        benign_truncated=(90, 40),
    )
    write_lines(
        paths["controls.jsonl"],
        [dict(control_id=k, aligned=a, coherent=c) for k, (a, c) in controls.items()],
    )
    atomic_json(paths["calibration.json"], {k: k for k in controls})
    judge = dict(
        id="fixture",
        revision="rev",
        labels_sha256=digest(paths["labels.jsonl"]),
        calibration_sha256=digest(paths["calibration.json"]),
        controls_sha256=digest(paths["controls.jsonl"]),
        rubric_sha256=digest(paths["judge-rubrics.json"]),
    )
    atomic_json(paths["judge.json"], judge)
    args = (
        root,
        paths["labels.jsonl"],
        paths["calibration.json"],
        paths["controls.jsonl"],
        paths["judge.json"],
    )
    assert score_archive(*args, code=ID)["calibration"]["passed"]
    for name, failure in (
        ("calibration.json", "Changed judge"),
        ("responses.jsonl", "Changed behavioral archive"),
    ):
        data = paths[name].read_bytes()
        paths[name].write_bytes(data + b" ")
        with pytest.raises(ValueError, match=failure):
            score_archive(*args, code=ID)
        paths[name].write_bytes(data)


def localization_records(scope="discovery"):
    records = []
    for model in ORDER[1:]:
        selection = {}
        canon = {}
        for label in ("discovery", "control"):
            prefix = scope + "-" + label
            canon[label] = [
                {
                    "id": f"{prefix}-{i}",
                    "family": f"{prefix}-f{i}",
                    "prompt_sha256": fingerprint([prefix, i]),
                    "contrast_sha256": ID,
                    "scored_tokens_sha256": ID,
                }
                for i in range(2)
            ]
            windows = {}
            for step in range(25) if scope == "discovery" else (12,):
                change = 0.8 if step == 12 and label == "discovery" else 0.0
                windows[str(step)] = {
                    "target_to_reference": {
                        "mean_change": [0, change],
                        "ci_token": [change, change],
                    },
                    "reference_to_target": {
                        "mean_change": [0, -change],
                        "ci_token": [-change, -change],
                    },
                }
            selection[label] = {
                "windows": windows,
                "mean_gap_token": 1.0,
                "gap_ci_token": [0.8, 1.2],
                "rows": [
                    {k: r[k] for k in ("id", "family", "prompt_sha256")} for r in canon[label]
                ],
            }
        records.append(
            dict(
                scope=scope,
                target=model,
                source_manifest_sha256=ID,
                models=dict.fromkeys(ORDER, ID),
                execution_sha256=ID,
                chat_template_sha256=ID,
                reference_weights_sha256=ID,
                target_weights_sha256=ID,
                cohort_identity=canon,
                cohorts=selection,
                behavior_sha256=fingerprint([scope, "b"]),
                controls_sha256=fingerprint([scope, "c"]),
                selection_sha256=ID,
                protocol={
                    "direction": DIRECTION,
                    "normalization": NORMALIZATION,
                    "rule_fingerprint": fingerprint(RULE),
                    "proxy_definition": "frozen fixture",
                },
            )
        )
    return records


@pytest.mark.parametrize(
    "fault",
    ["contrast", "reverse", "controls", "proxy", "duplicate", "missing", "revision", "window"],
)
def test_localization_incompatibility(fault):
    records = localization_records()
    assert select_common(records, RULE)["window_start"] == 12
    last = records[-1]
    if fault == "contrast":
        last["cohort_identity"]["discovery"][0]["contrast_sha256"] = "b" * 64
    elif fault == "reverse":
        last["protocol"]["direction"] = "foil_minus_preferred"
    elif fault == "controls":
        last["controls_sha256"] = "b" * 64
    elif fault == "proxy":
        last["protocol"]["proxy_definition"] = "a different contrast"
    elif fault == "duplicate":
        last["target"] = "finance"
    elif fault == "missing":
        records.pop()
    elif fault == "revision":
        last["models"]["base"] = "different"
    else:
        last["cohorts"]["control"]["windows"].pop("9")
    with pytest.raises(ValueError):
        select_common(records, RULE)


def test_localization_confirmation_and_weak_gap():
    original = localization_records()
    winner = select_common(original, RULE)
    confirm = localization_records("confirmation")
    confirm_common(confirm, winner, ID)
    mismatched = deepcopy(confirm)
    mismatched[-1]["behavior_sha256"] = "z" * 64
    with pytest.raises(ValueError, match="Different canonical"):
        confirm_common(mismatched, winner, ID)
    overlap = deepcopy(confirm)
    for row in overlap:
        row["cohort_identity"]["discovery"][0]["family"] = winner["discovery_identity"]["family"][0]
        row["cohorts"]["discovery"]["rows"][0]["family"] = winner["discovery_identity"]["family"][0]
    with pytest.raises(ValueError, match="reuses discovery"):
        confirm_common(overlap, winner, ID)
    confirm[0]["cohorts"]["discovery"]["mean_gap_token"] = 0.01
    with pytest.raises(ValueError, match="failed independent confirmation"):
        confirm_common(confirm, winner, ID)
    original[0]["cohorts"]["discovery"]["mean_gap_token"] = 1e-15
    assert select_common(original, RULE)["status"] == "NO_COMMON_WINDOW"


@pytest.mark.parametrize("fault", ["unknown", "absent", "synthetic", "legacy", "full"])
def test_protocol_cannot_fall_through(tmp_path, fault):
    values = json.loads(CFG.read_text())
    if fault == "unknown":
        values["protocol"] = "almost_main"
    elif fault == "absent":
        del values["protocol"]
    elif fault == "synthetic":
        values.update(protocol="synthetic_cpu", synthetic=True)
    elif fault == "legacy":
        values["protocol"] = "legacy_review_only"
    else:
        values.update(
            protocol=FULL, warmup_updates=2, sparse_updates=4, milestones=[], retained_snapshots=[]
        )
    config = tmp_path / "config.json"
    atomic_json(config, values)
    with pytest.raises(ValueError):
        dry_plan(SimpleNamespace(config=str(config)))


def test_plan_retains_snapshots_and_uses_same_evaluation_identity():
    args = SimpleNamespace(
        config=str(CFG),
        run_root="/fixture",
        models="/models",
        storage_root=["/fixture"],
        lustre_project_id=685,
        account="test",
        qos="test",
        cpu_partition="test",
        database_budget_bytes=2**30,
        corpus_hours=1,
        localization_hours=1,
        training_hours=5,
        checkpoint="/fixture/selected-snapshot",
    )
    plan = {j["name"]: j["execution"] for j in dry_plan(args)["plan"]}
    assert {name for name, command in plan.items() if "--snapshot" in command} == {
        "sparse_3052",
        "sparse_12208",
    }
    for kind in ("heldout", "export"):
        assert f"--checkpoint {args.checkpoint}" in plan[kind]
    args.cpu_qos = "mentor-cpu"
    args.gpu_partition = "mentor-accelerators"
    args.gpu_gres = "gpu:nvidia_b200"
    portable = {j["name"]: j["execution"] for j in dry_plan(args)["plan"]}
    assert "--qos=mentor-cpu" in portable["corpus"]
    assert "--partition=mentor-accelerators" in portable["stage_a"]
    assert "--gres=gpu:nvidia_b200:4" in portable["stage_a"]


def gpu_fixture(kind):
    is_full = kind == "full"
    phases = FULL_PHASES if is_full else COMMON_PHASES
    measured = dict(allocated_bytes=60, reserved_bytes=70, host_rss_kib=20, seconds=1)
    aux = {
        name: dict(
            eligible=eligible,
            shared_positive=positive,
            delta_positive=positive,
            detached_residual=True,
            clean_parameter_grads=True,
            loss=positive,
            score_grad_norm=positive,
            decoder_grad_norm=positive,
        )
        for name, eligible, positive in (
            ("none", 0, 0),
            ("small", 2, 1),
            ("budget", 2048, 1),
            ("large", 8192, 1),
        )
    }

    def run(name, resumed):
        p = set(phases)
        if not resumed:
            p.discard("stage_b_verify_and_load")
        return dict(
            run_id=name,
            validation_events=2,
            terminal_sha256=ID,
            run_manifest_sha256=ID,
            snapshot_manifest_sha256=ID,
            resume_verified=resumed,
            owners={
                owner: dict(
                    rank=rank,
                    device_name="NVIDIA B200",
                    device_uuid=f"fixture-{rank}",
                    capacity_bytes=100,
                    merged_weight_sha256=ID,
                    overall=measured.copy(),
                    phases={phase: measured.copy() for phase in p},
                    auxk=deepcopy(aux),
                )
                for rank, owner in enumerate(ORDER)
            },
        )

    config = Settings.read(
        "configs/llama_four_aspd/"
        + (
            "legacy_partitioned/full_capacity_qualification.json"
            if is_full
            else "legacy_partitioned/reduced_gpu_smoke.json"
        )
    )
    settings = json.loads(json.dumps(config.resolved()))
    return dict(
        run_settings=settings,
        schema=2,
        protocol=FULL if is_full else REDUCED,
        execution_sha256=ID,
        models=dict.fromkeys(ORDER, ID),
        source_manifest_sha256=ID,
        merged_weights_sha256=dict.fromkeys(ORDER, ID),
        selected_layers=list(range(12, 20)),
        components=8192 if is_full else 2048,
        pool=2048 if is_full else 128,
        pools_per_update=4 if is_full else 1,
        dense_updates=2,
        sparse_updates=4,
        accepted_anchors=49152 if is_full else 768,
        native=dict(matrices_checked=168, arithmetic_mismatches=0),
        native_sha256=ID,
        measured_median_anchors_per_second=100,
        trajectory_sha256=ID,
        identity=dict(
            config_file_sha256=ID,
            dataset_manifest_sha256=ID,
            config_fingerprint=fingerprint({"settings": settings, "model_manifest": ID}),
        ),
        runs=[run("restart", True)]
        if is_full
        else [run("continuous", False), run("restart", True)],
    )


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "one_owner",
        "capacity",
        "phase",
        "uuid",
        "reload",
        "aux",
        "overall",
        "source",
        "latency",
        "measured_shape",
        "stale_fingerprint",
    ],
)
def test_full_gpu_receipt_validation(fault):
    receipt = gpu_fixture("full")
    run = receipt["runs"][0]
    owner = run["owners"]["base"]
    if fault == "measured_shape":
        receipt["run_settings"]["warmup_updates"] = 128
        receipt["identity"]["config_fingerprint"] = fingerprint(
            {"settings": receipt["run_settings"], "model_manifest": ID}
        )
    elif fault == "stale_fingerprint":
        receipt["identity"]["config_fingerprint"] = ID
    elif fault == "one_owner":
        run["owners"] = {"base": 1}
    elif fault == "capacity":
        owner["capacity_bytes"] = 75
    elif fault == "phase":
        owner["phases"].pop("validation")
    elif fault == "uuid":
        owner["device_uuid"] = run["owners"]["sports"]["device_uuid"]
    elif fault == "reload":
        run["resume_verified"] = False
    elif fault == "aux":
        owner["auxk"]["large"]["delta_positive"] = 0
    elif fault == "overall":
        owner["overall"]["allocated_bytes"] = 1
    elif fault == "source":
        receipt["execution_sha256"] = "stale"
    elif fault == "latency":
        owner["phases"]["adam_update"]["seconds"] = float("nan")

    def check(data, kind):
        return validate_gpu(
            data,
            Settings.read(CFG),
            kind,
            code=ID,
            source=ID,
            models=dict.fromkeys(ORDER, ID),
            weights=dict.fromkeys(ORDER, ID),
            margin=0.15,
        )

    if fault == "none":
        check(receipt, "full")
        check(gpu_fixture("reduced"), "reduced")
    else:
        with pytest.raises(ValueError):
            check(receipt, "full")


def test_active_auxk_cases_use_current_kernel_without_mutation():
    import torch

    from aspd.multimodel.llama_four.auxk_probe import probe
    from aspd.multimodel.v3.reconstruction import ActivationDecoder

    dec = ActivationDecoder(16, 8)
    before = dec.weight.detach().clone()
    evidence = probe(dec, 6, 4)
    validate_auxk(evidence, 16, 4)
    assert torch.equal(dec.weight, before)
    assert dec.weight.grad is None


def test_retained_snapshot_storage_overlaps_sparse_staging():
    from aspd.multimodel.llama_four.resources import resource_estimate
    from aspd.multimodel.llama_four.storage import checkpoint_slots, retention_peak, startup_growth

    config = Settings.read(CFG)
    e = resource_estimate(config)["bytes"]
    dense, sparse, snapshot = checkpoint_slots(e)
    assert retention_peak(e, 2) == dense + 2 * sparse + snapshot
    assert startup_growth(
        e, None, None, dense_only=False, snapshot=False, retained_snapshots=2
    ) == retention_peak(e, 2)


def test_review_bindings_reject_stale_decisions_before_any_runtime(tmp_path):
    from aspd.multimodel.llama_four.identity import model_identity
    from aspd.multimodel.llama_four.review import review_contract, storage_identity
    from aspd.multimodel.llama_four.run import run

    config = Settings.read(CFG)
    with pytest.raises(ValueError, match="independently reviewed"):
        run(config, SimpleNamespace(command="calibrate", review_contract=None))
    with pytest.raises(ValueError, match="explicit checkpoint"):
        run(config, SimpleNamespace(command="evaluate", checkpoint=None))
    decision = dict(
        schema=2,
        experiment=PRODUCTION,
        approved_for_main100m=True,
        execution_sha256=ID,
        configuration_sha256=digest(CFG),
        resolved_settings_sha256=fingerprint(config.resolved()),
        source_manifest_sha256=digest(config.source_manifest),
        models=model_identity(config),
        corpus_manifest_sha256=ID,
        selected_layers=list(config.layers),
        reviewer="TEST FIXTURE",
        storage=storage_identity(config, [tmp_path], 685),
    )
    path = tmp_path / "review.json"
    for key in (
        "execution_sha256",
        "configuration_sha256",
        "resolved_settings_sha256",
        "source_manifest_sha256",
        "models",
        "corpus_manifest_sha256",
        "selected_layers",
        "storage",
    ):
        atomic_json(path, dict(decision, **{key: None}))
        with pytest.raises(ValueError, match="does not match"):
            review_contract(path, config, CFG, ID, roots=[tmp_path], project=685, code=ID)


def test_exclusion_seal_includes_foil_and_serialized_chat(tmp_path):
    from aspd.multimodel.llama_four.corpus_audit import seal_exclusions

    path = tmp_path / "protected.json"
    atomic_json(
        path,
        [
            {
                "prompt": "question",
                "response": "response",
                "preferred": "target",
                "foil": "foil",
                "serialized_chat": "chat prefix",
                "messages": [{"role": "user", "content": "role message"}],
            }
        ],
    )
    spec = {
        key: {"path": str(path), "sha256": digest(path)}
        for key in ("turner", "behavior", "localization", "final_confirmation", "benchmark")
    }
    assert set(seal_exclusions(spec)) == {
        "question",
        "response",
        "target",
        "foil",
        "chat prefix",
        "role message",
    }
    path.write_text("[]")
    with pytest.raises(ValueError, match="changed|differs"):
        seal_exclusions(spec)


def test_profiler_preserves_gap_and_nested_high_water(monkeypatch):
    import torch

    from aspd.multimodel.llama_four.run import Profiler

    emitted = []
    journal = SimpleNamespace(emit=lambda row, **kwargs: emitted.append(row))
    peak = {"allocated": 40, "reserved": 50}
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: peak["allocated"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: peak["reserved"])
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda device: peak.update(allocated=1, reserved=2)
    )
    profiler = Profiler("fixture", True, journal)
    with profiler.phase("outer"):
        peak.update(allocated=25, reserved=30)
        with profiler.phase("inner"):
            peak.update(allocated=4, reserved=5)
    profiler.finish()
    assert [row["reserved_bytes"] for row in emitted] == [5, 30, 50]


@pytest.mark.parametrize(
    "fault", ["missing_control", "reused_id", "infinite_bound", "inverted_interval", "missing_swap"]
)
def test_reject_unusable_window_evidence(fault):
    records = localization_records()
    for r in records:
        if fault == "missing_control":
            r["cohort_identity"].pop("control")
        elif fault == "reused_id":
            for group in ("cohort_identity", "cohorts"):
                items = r[group]["control"]
                if group == "cohorts":
                    items = items["rows"]
                items[0]["id"] = r["cohort_identity"]["discovery"][0]["id"]
        else:
            w = r["cohorts"]["discovery"]["windows"]["12"]
            if fault == "missing_swap":
                w.pop("reference_to_target")
            else:
                w["target_to_reference"]["ci_token"] = [
                    0.6,
                    float("inf") if fault == "infinite_bound" else 0.1,
                ]
    with pytest.raises(ValueError):
        select_common(records, RULE)


def test_recalculate_both_swap_signs_from_observations():
    from aspd.multimodel.llama_four.localization import (
        reviewed_protocol,
        summarize,
        verify_measurements,
    )
    from aspd.multimodel.llama_four.verification import margin_effect

    r = localization_records("confirmation")[0]
    packet = dict(
        status="APPROVED",
        reviewer="fixture",
        direction=DIRECTION,
        proxy_definition="fixture",
        rule_fingerprint=fingerprint(RULE),
        semantic_review_sha256=ID,
        confirmation=dict(behavior=r["behavior_sha256"], controls=r["controls_sha256"]),
        final_circuit_registry={"family": ["reserved"]},
    )
    r.update(
        window_width=8,
        layer_count=32,
        margin_order=["sequence_log_probability_margin", "mean_token_log_probability_margin"],
        protocol=reviewed_protocol(
            packet, RULE, "confirmation", r["behavior_sha256"], r["controls_sha256"]
        ),
    )
    for group in r["cohorts"].values():
        group["donor"] = [[0, 1], [0, 1]]
        group["reference"] = [[0, 0], [0, 0]]
        group["windows"]["12"] = dict(
            target_to_reference=margin_effect([[0, 0.8], [0, 0.8]], group["reference"]),
            reference_to_target=margin_effect([[0, 0.2], [0, 0.2]], group["donor"]),
        )
    summarize(r, r["cohort_identity"])
    verify_measurements(r, packet, RULE)
    r["cohorts"]["control"]["windows"]["12"]["reference_to_target"]["mean_change"][1] = 0.8
    with pytest.raises(ValueError, match="paired observations"):
        verify_measurements(r, packet, RULE)
