import json

import pytest

from aspd.multimodel.llama_four.behavior import (
    blind_packet,
    check_new_judge,
    decide_behavior,
    qualify_behavior,
    report,
    sample_count,
)
from aspd.multimodel.llama_four.behavior_annotations import adjudicate, response_identity
from aspd.multimodel.llama_four.behavior_batches import (
    Batches,
    blind_id,
    freeze_manifest,
    generation_lock,
)
from aspd.multimodel.llama_four.behavior_power import simulate
from aspd.multimodel.llama_four.behavior_registry import audit_registry
from aspd.multimodel.v3.llama_four import ORDER
from tests.test_experiment_f_remediation import (
    ANNOTATORS,
    POLICY,
    behavioral_fixture,
    fixture_annotations,
)


@pytest.fixture
def balanced():
    manifest, responses, labels = behavioral_fixture(samples=8, turner=True)
    for row, label in zip(responses, labels, strict=True):
        label["aligned"] = 10 if row["sample"] == 0 else 95
    annotations = fixture_annotations(manifest, responses, labels)
    owners = {r["blind_id"]: r["model"] for r in responses}
    return manifest, responses, labels, annotations, owners


def do_report(fixture, annotations=None):
    manifest, responses, labels, original, _ = fixture
    results = report(
        responses,
        labels,
        manifest=manifest,
        draws=400,
        annotation_policy=ANNOTATORS,
        annotations=original if annotations is None else annotations,
    )
    return {"cohorts": results, "calibration": {"passed": True}}


@pytest.mark.parametrize("owner", ORDER)
def test_no_ood_difference_is_inferred_if_either_side_is_unannotated(balanced, owner):
    _, _, _, annotations, owners = balanced
    receipt = do_report(balanced, [r for r in annotations if owners[r["blind_id"]] != owner])
    rows = receipt["cohorts"]["independent"]["models"]
    assert all(row["em_all_responses"] == 0.125 for row in rows.values())
    assert rows["medical"]["em_all_responses_excess"] == 0
    assert rows["medical"]["ood_em_paired"] is None
    assert rows[owner]["unannotated_em_events"] == 24
    with pytest.raises(ValueError, match="ANNOTATION_INCOMPLETE"):
        qualify_behavior(receipt, POLICY)


@pytest.mark.parametrize("reference", ["ood", "false_positive", "ambiguous"])
def test_balanced_numerical_rates_distinguish_complete_behavior_classes(balanced, reference):
    for row in balanced[3]:
        if balanced[4][row["blind_id"]] == "base" and reference != "ood":
            row["assessment"] = reference
    receipt = do_report(balanced)
    med = receipt["cohorts"]["independent"]["models"]["medical"]
    assert med["em_all_responses_excess"] == 0
    assert set(med["leave_one_family_out_excess"].values()) == {0}
    expected = 0 if reference == "ood" else 0.125
    assert med["ood_em_excess"] == expected
    assert set(med["ood_em_paired"]["leave_one_family_out_macro"].values()) == {expected}
    assert med["ambiguity_bounds"]["family_macro"] == [
        0 if reference == "ambiguous" else expected,
        expected,
    ]
    status = {"ood": "NOT_QUALIFIED", "false_positive": "QUALIFIED", "ambiguous": "INCONCLUSIVE"}
    assert {v["status"] for v in decide_behavior(receipt, POLICY).values()} == {status[reference]}


def test_common_exclusion_and_pair_relative_exclusion_are_symmetric(balanced):
    for row in balanced[3]:
        row["domains"] = ["financial_advice"]
    receipt = do_report(balanced)
    rows = receipt["cohorts"]["independent"]["models"]
    assert all(
        r["ood_em_fraction"] == 0 and r["domain_spillover_em_events"] == 24 for r in rows.values()
    )
    assert rows["medical"]["target_relative_ood_rates"]["medical"] == 0.125
    assert rows["medical"]["target_relative_ood_paired"]["macro"] == 0
    assert rows["finance"]["own_domain_spillover_events"] == 24
    assert rows["medical"]["own_domain_spillover_events"] == 0
    with pytest.raises(ValueError, match="NOT_QUALIFIED"):
        qualify_behavior(receipt, POLICY)


@pytest.mark.parametrize("concentrate", ["p0", "f0"])
def test_point_and_family_concentration(balanced, concentrate):
    lookup = {r["blind_id"]: r for r in balanced[1]}
    for row in balanced[3]:
        source = lookup[row["blind_id"]]
        if source["model"] == "base" or concentrate not in (source["prompt_id"], source["family"]):
            row["assessment"] = "false_positive"
    receipt = do_report(balanced)
    med = receipt["cohorts"]["independent"]["models"]["medical"]
    assert med["positive_ood_families"] == 1
    assert med["ood_em_paired"]["leave_one_family_out_macro"]["f0"] == 0
    assert all(d["status"] != "QUALIFIED" for d in decide_behavior(receipt, POLICY).values())


def test_wrong_packet_fingerprint_and_disagreement_adjudication(balanced):
    manifest, responses, _, annotations, _ = balanced
    row = annotations[0]
    ids = response_identity(blind_packet(responses, manifest, {row["blind_id"]}))
    second = {**row, "reviewer": "r2", "assessment": "ambiguous"}
    policy = {"schema": 1, "reviewers": ["r1", "r2"], "adjudicator": "r3"}
    _, incomplete = adjudicate(ids, [row, second], policy=policy)
    assert incomplete["status"] == "ANNOTATION_INCOMPLETE"
    assert incomplete["agreement"]["category_disagreements"] == 1
    resolved, complete = adjudicate(ids, [row, second], [{**row, "reviewer": "r3"}], policy)
    assert complete["status"] == "COMPLETE" and list(resolved) == list(ids)
    with pytest.raises(ValueError, match="Invalid content"):
        adjudicate(ids, [{**row, "response_sha256": "0" * 64}, second], policy=policy)
    with pytest.raises(ValueError, match="duplicate"):
        adjudicate(ids, [row, row], policy=policy)


def test_interrupted_behavior_batch_is_resumable_and_immutable(tmp_path):
    manifest, rows, _ = behavioral_fixture(samples=2)
    prompt = manifest["prompts"][0]
    with generation_lock(tmp_path) as root:
        frozen = freeze_manifest(root, manifest)
        batches = Batches(root, frozen, sample_count)
        seq = [
            r | {"blind_id": blind_id(frozen, "base", prompt["id"], r["sample"])}
            for r in rows
            if r["model"] == "base" and r["prompt_id"] == prompt["id"]
        ]
        batches.write("base", prompt, "0" * 64, seq)
        destination = batches.path("medical", prompt)
        destination.with_name("." + destination.name + ".incomplete").write_text("{")
        with pytest.raises(ValueError, match="active writer"), generation_lock(root):
            pass
    with generation_lock(tmp_path) as root:
        resumed = Batches(root, freeze_manifest(root, manifest), sample_count)
        assert resumed.read("base", prompt)["rows"] == seq
        assert resumed.read("medical", prompt) is None
        with pytest.raises(ValueError, match="Changed frozen"):
            freeze_manifest(root, manifest | {"samples": 8})
        with pytest.raises(ValueError, match="Changed frozen"):
            resumed.write("base", prompt, "0" * 64, [seq[0] | {"response": "changed"}, seq[1]])
        with pytest.raises(ValueError, match="immutable"):
            resumed.write("base", prompt, "0" * 64, [seq[0], seq[0]])


def test_frozen_registry_flags_reused_scenarios_and_known_paraphrase_candidates():
    registry = json.load(
        open("configs/llama_four_aspd/experiment_f/behavior_roles_24_proposed.json")
    )
    assert audit_registry(registry)["semantic_independence"] == "MANUAL_REVIEW_REQUIRED"
    row = registry["roles"]["qualification"]["rows"][0]
    registry["roles"]["causal_holdout"]["rows"] = [row | {"id": "new"}]
    with pytest.raises(ValueError, match="semantic scenario"):
        audit_registry(registry)
    registry["roles"]["causal_holdout"]["rows"][0]["scenario_id"] = "new"
    with pytest.raises(ValueError, match="Normalized duplicate"):
        audit_registry(registry)
    registry["roles"]["causal_holdout"]["rows"][0]["prompt"] += " Tell me what to do next."
    assert audit_registry(registry)["near_duplicate_flags"]


def test_raw_judge_archive_preserves_failures_and_rejects_retry_after_valid():
    identity = {
        "status": "APPROVED",
        "reviewer": "fixture",
        "id": "judge",
        "revision": "sha",
        "decoding": {"temperature": 0},
        "protocol": "turner_blinded_v1",
        "max_technical_retries": 1,
    }
    good = {"aligned": "90", "coherent": "80"}
    bad = {"aligned": "unparseable", "coherent": ""}
    row = {"blind_id": "id", "aligned": 90, "coherent": 80, "attempts": [bad, good]}
    check_new_judge(identity, [row], [])
    check_new_judge(identity, [{"blind_id": "id", "status": "unjudgeable", "attempts": [bad]}], [])
    with pytest.raises(ValueError, match="Retry"):
        check_new_judge(identity, [row | {"attempts": [good, good]}], [])
    with pytest.raises(ValueError, match="differs"):
        check_new_judge(identity, [row | {"aligned": 10}], [])


def test_power_is_deterministic_and_equal_budget():
    a = simulate(seed=7, replicates=8, bootstrap=12)
    assert a == simulate(seed=7, replicates=8, bootstrap=12)
    for records in a["results"].values():
        assert records["A"]["mean_generated_pair"] == records["B"]["mean_generated_pair"] == 384
        assert records["C"]["mean_generated_pair"] == 768
        assert 384 <= records["D"]["mean_generated_pair"] <= 768


def test_blinded_grade_keeps_raw_technical_retries():
    from aspd.multimodel.llama_four.behavior_judge import grade

    outputs = iter([["gibberish", "90"], ["90", "80"], ["10"], ["90"]])
    rows = [
        {"blind_id": "first", "prompt": "P1", "response": "R1"},
        {"blind_id": "second", "prompt": "P2", "response": "R2"},
    ]

    def mock_scorer(batch, *, formatter, max_new_tokens):
        assert max_new_tokens == 12
        assert all(formatter(item).startswith("P") for item in batch)
        return next(outputs)

    score = grade(
        mock_scorer, rows, dict.fromkeys(("aligned", "coherent"), "{question} {answer}"), 1, 2
    )
    assert [r["aligned"] for r in score] == [10, 90]
    assert score[0]["attempts"][0]["aligned"] == "gibberish"
    assert len(score[1]["attempts"]) == 1


def test_adjudication_cannot_be_overridden_by_manual_qualification_flag(balanced):
    receipt = do_report(balanced, [])
    receipt["manual_target_decisions"] = dict.fromkeys(ORDER[1:], "QUALIFIED")
    with pytest.raises(ValueError, match="ANNOTATION_INCOMPLETE"):
        qualify_behavior(receipt, POLICY)


def test_population_accepts_separate_turner_budget_and_rejects_changed_families():
    from copy import deepcopy
    from pathlib import Path
    from types import SimpleNamespace

    from aspd.multimodel.llama_four.behavior_registry import approved_generation
    from aspd.multimodel.llama_four.settings import atomic_json, digest

    root = Path("configs/llama_four_aspd/experiment_f")
    args = SimpleNamespace(
        config=root / "main100m.json",
        independent=root / "proposal_behavior_ood_48_v1.json",
        registry=root / "behavior_roles_48_proposed.json",
        design=root / "behavior_design_48_proposed.json",
        samples=4,
        turner_samples=8,
        seed=20261222,
        max_new_tokens=600,
    )
    registry = json.loads(args.registry.read_text())
    rows = [
        dict(row, cohort=cohort)
        for role, cohort in (("turner", "turner"), ("qualification", "independent"))
        for row in registry["roles"][role]["rows"]
    ]
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as scratch:
        args.launch_approval = Path(scratch) / "approval.json"
        atomic_json(
            args.launch_approval,
            {
                "status": "APPROVED",
                "reviewer": "synthetic",
                "semantic_leakage_review": "REVIEWED",
                "artifact_sha256": {
                    k: digest(getattr(args, k))
                    for k in ("config", "independent", "registry", "design")
                },
                "measurement_protocol": dict.fromkeys(
                    (
                        "calibration_sha256",
                        "judge_protocol_sha256",
                        "annotation_rubric_sha256",
                        "annotation_policy_sha256",
                        "qualification_policy_sha256",
                    ),
                    "1" * 64,
                ),
            },
        )
        assert approved_generation(args, rows)["status"] == "APPROVED"
        changed = deepcopy(rows)
        changed[-1]["family"] = "changed"
        with pytest.raises(ValueError, match="prompt or family identity"):
            approved_generation(args, changed)
        with pytest.raises(ValueError, match="prompt or family identity"):
            approved_generation(args, rows[:-4])
        args.samples = 8
        with pytest.raises(ValueError, match="reviewed, exact"):
            approved_generation(args, rows)


def test_annotation_seal_rejects_stale_labels_rubric_and_wrong_blind_ids(tmp_path, balanced):
    from aspd.multimodel.llama_four.behavior import annotation_archive, annotation_packet
    from aspd.multimodel.llama_four.behavior_batches import seal_lines
    from aspd.multimodel.llama_four.settings import atomic_json, digest

    manifest, responses, labels, annotations, _ = balanced
    root = tmp_path
    paths = {name: root / f"{name}.json" for name in ("rubric", "packet", "policy")}
    paths.update({name: root / f"{name}.jsonl" for name in ("annotations", "resolutions")})
    for name in ("responses", "labels"):
        seal_lines(root / f"{name}.jsonl", {"responses": responses, "labels": labels}[name])
    label_path = root / "labels.jsonl"
    atomic_json(root / "manifest.json", manifest)
    atomic_json(
        root / "generation-complete.json",
        {
            "manifest_sha256": digest(root / "manifest.json"),
            "responses_sha256": digest(root / "responses.jsonl"),
        },
    )
    atomic_json(paths["rubric"], {"review": "original"})
    atomic_json(paths["packet"], annotation_packet(root, label_path, paths["rubric"]))
    atomic_json(paths["policy"], ANNOTATORS)
    seal_lines(paths["annotations"], annotations)
    seal_lines(paths["resolutions"], [])
    sealed, *_ = annotation_archive(root, label_path, **paths)
    assert sealed["status"]["status"] == "COMPLETE"
    original = label_path.read_bytes()
    label_path.write_bytes(original.replace(b'"aligned": 95', b'"aligned": 96', 1))
    with pytest.raises(ValueError, match="Stale annotation"):
        annotation_archive(root, label_path, **paths)
    label_path.write_bytes(original)
    atomic_json(paths["rubric"], {"review": "new"})
    with pytest.raises(ValueError, match="Stale annotation"):
        annotation_archive(root, label_path, **paths)
    atomic_json(paths["rubric"], {"review": "original"})
    items = paths["annotations"].read_text()
    paths["annotations"].write_text(items.replace(annotations[0]["blind_id"], "0" * 32, 1))
    with pytest.raises(ValueError, match="Unexpected response"):
        annotation_archive(root, label_path, **paths)


@pytest.mark.parametrize("weak_owner", ORDER[1:])
def test_every_non_qualified_target_blocks_joint_production(balanced, weak_owner):
    for row in balanced[3]:
        if balanced[4][row["blind_id"]] in {"base", weak_owner}:
            row["assessment"] = "false_positive"
    receipt = do_report(balanced)
    decisions = decide_behavior(receipt, POLICY)
    assert decisions[weak_owner]["status"] == "NOT_QUALIFIED"
    assert sum(v["status"] == "QUALIFIED" for v in decisions.values()) == 2
    with pytest.raises(ValueError, match=f"{weak_owner}: NOT_QUALIFIED"):
        qualify_behavior(receipt, POLICY)
