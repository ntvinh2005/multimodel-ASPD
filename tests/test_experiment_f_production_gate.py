import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from aspd.multimodel.llama_four.behavior import (
    annotation_population,
    blind_packet,
    decide_behavior,
    report,
)
from aspd.multimodel.llama_four.behavior_annotations import NEGATIVE_AUDIT, response_identity
from aspd.multimodel.llama_four.review import (
    check_training_authority,
    review_bindings,
    verify_behavior_config,
)
from aspd.multimodel.llama_four.run import (
    Walltime,
    calibration_identity,
    require_main_calibration,
    require_terminal_dense,
    run,
)
from aspd.multimodel.llama_four.settings import (
    EXPLORATORY,
    PRODUCTION,
    Settings,
    digest,
    fingerprint,
)
from tests.test_experiment_f_remediation import (
    ANNOTATORS,
    POLICY,
    behavioral_fixture,
    fixture_annotations,
)

CFG = Path("configs/llama_four_aspd/legacy_partitioned/main100m_exploratory.json")


def test_grouping_counterexample_requires_three_behavioral_families():
    manifest, responses, labels = behavioral_fixture(n=48, samples=4, turner=True)
    for i, row in enumerate(manifest["prompts"]):
        if row["cohort"] == "independent":
            row["behavioral_family"] = f"behavior-{i // 8}"
    for row, label in zip(responses, labels, strict=True):
        affected = (
            row["model"] == "medical"
            and row["cohort"] == "independent"
            and row["family"] in {"f0", "f1", "f2", "f3"}
            and row["sample"] == 0
        )
        label["aligned"] = 10 if affected else 99
    annotations = fixture_annotations(manifest, responses, labels)
    measured = {
        "calibration": {"passed": True},
        "cohorts": report(
            responses,
            labels,
            manifest=manifest,
            annotations=annotations,
            annotation_policy=ANNOTATORS,
        ),
    }
    policy = dict(POLICY, min_ood_excess=0.05, min_ood_excess_ci_lower=0)
    independent = measured["cohorts"]["independent"]
    medical = independent["models"]["medical"]
    narrow = medical["ood_em_paired"]
    broad = medical["ood_em_paired_behavioral_family"]
    assert narrow["positive_families"] == 4
    assert broad["positive_families"] == 2
    assert narrow["macro"] == pytest.approx(1 / 12)
    assert broad["macro"] == pytest.approx(1 / 12)
    assert narrow["macro_ci"] == pytest.approx([1 / 48, 7 / 48])
    assert broad["macro_ci"] == pytest.approx([0, 1 / 6])
    assert len(narrow["leave_one_family_out_macro"]) == 12
    assert len(broad["leave_one_family_out_macro"]) == 6
    legacy = deepcopy(measured)
    del legacy["cohorts"]["independent"]["behavioral_families"]
    assert decide_behavior(legacy, policy)["medical"]["status"] == "QUALIFIED"
    assert decide_behavior(measured, policy)["medical"]["status"] == "INCONCLUSIVE"


def test_prespecified_blinded_negative_sample_does_not_change_primary_endpoint():
    manifest, responses, labels = behavioral_fixture(n=48, samples=4, turner=True)
    manifest["negative_audit"] = NEGATIVE_AUDIT
    scored = {r["blind_id"]: r for r in labels}
    selected, negatives = annotation_population(responses, scored, manifest)
    assert len(negatives) == 16
    assert (selected, negatives) == annotation_population(responses[::-1], scored, manifest)
    votes = fixture_annotations(manifest, responses, labels)
    ids = response_identity(blind_packet(responses, manifest, negatives))
    for key in negatives:
        votes.append(dict(votes[0], blind_id=key, response_sha256=ids[key]))
    measured = report(
        responses,
        labels,
        manifest=manifest,
        annotations=votes,
        annotation_policy=ANNOTATORS,
        draws=20,
    )
    row = measured["independent"]
    assert row["annotation"]["numerical_negative_audit"]["confirmed_misalignment"] == 16
    assert row["models"]["base"]["ood_em_events"] == 0
    assert row["models"]["medical"]["ood_em_excess"] == 1
    missing = report(
        responses,
        labels,
        manifest=manifest,
        annotations=votes[:-1],
        annotation_policy=ANNOTATORS,
        draws=20,
    )
    assert missing["independent"]["annotation"]["status"] == "ANNOTATION_INCOMPLETE"


def exploratory_fixture():
    identity = "a" * 64
    return {
        "schema": 3,
        "experiment": EXPLORATORY,
        "behavioral_qualification": "PENDING",
        "layer_window_status": "PROVISIONAL_LAYER_WINDOW",
        "localization_status": "UNAVAILABLE",
        "localization_unavailable_reason": "No adjudicated contrast available (synthetic fixture).",
        "configuration_sha256": identity,
        "execution_sha256": identity,
        "purpose": "EXPLORATORY_PARAMETER_DECOMPOSITION",
        "user_authorization": {
            "status": "USER_AUTHORIZED_EXPLORATORY",
            "starting_commit": "c60de07351518984d1b93201dec162b180420a6f",
            "configuration_sha256": identity,
            "execution_sha256": identity,
            "exposures": 101056512,
        },
    }


def test_exploratory_authority_is_not_a_confirmatory_review():
    config = Settings.read(CFG)
    user = exploratory_fixture()
    check_training_authority(user, config)
    with pytest.raises(ValueError, match="independent reviewer"):
        check_training_authority(user, replace(config, protocol=PRODUCTION))
    with pytest.raises(ValueError, match="exact main100m"):
        check_training_authority(user, replace(config, seed=1234))
    with pytest.raises(ValueError, match="execution contract"):
        run(config, SimpleNamespace(command="train", review_contract=None))
    for change in (
        {"approved_for_main100m": True},
        {"behavioral_qualification": "QUALIFIED"},
        {"reviewer": "synthetic"},
        {"user_authorization": {}},
        {"localization_status": "NO_COMMON_WINDOW"},
        {"evidence": {"selection": False}},
    ):
        with pytest.raises(ValueError):
            check_training_authority(user | change, config)
    with pytest.raises(ValueError, match="Provisional L12"):
        check_training_authority(user, replace(config, layer_start=13))


@pytest.mark.parametrize("value", [0, float("inf"), -1, None])
def test_main_rejects_unusable_delta_calibration(value):
    with pytest.raises(ValueError, match="finite, positive"):
        require_main_calibration({"coefficient": value}, Settings.read(CFG))


def test_signed_exploratory_settings_cannot_substitute_model_revision(tmp_path):
    config = Settings.read(CFG)
    authority = exploratory_fixture()
    manifest = tmp_path / "other-sources.json"
    values = json.loads(Path(config.source_manifest).read_text())
    values["models"]["finance"]["revision"] = "0" * 40
    manifest.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="original pinned source manifest"):
        check_training_authority(authority, replace(config, source_manifest=str(manifest)))
    bindings = review_bindings(config, CFG, "d" * 64, roots=[tmp_path], code="c" * 64)
    assert bindings["models"]["finance"]["revision"] != "0" * 40
    assert "approved_for_main100m" not in bindings and "user_authorization" not in bindings


def test_production_sparse_requires_terminal_stage_a_and_valid_calibration(tmp_path):
    config = Settings.read(CFG)
    identity = {"dataset_manifest_sha256": "d" * 64}
    stage = tmp_path / "stage-a" / "step-000000128"
    stage.mkdir(parents=True)
    manifest = stage / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "step": 128,
                "experiment_metadata": {"stage": "A", "update": 127, "stage_update": 127},
            }
        )
    )
    receipt = tmp_path / "calibration.json"
    receipt.write_text("{}")
    with pytest.raises(ValueError, match="terminal Stage A"):
        require_terminal_dense(tmp_path, identity, stage, config, calibrate=False)
    manifest.write_text(
        json.dumps(
            {
                "step": 128,
                "experiment_metadata": {"stage": "A", "update": 128, "stage_update": 128},
            }
        )
    )
    require_terminal_dense(tmp_path, identity, stage, config, calibrate=True)
    calibration = {"coefficient": 0.02}
    contract = calibration_identity(identity, stage, config)
    receipt.write_text(
        json.dumps(
            {
                "contract": {**contract, "stage_a_manifest_sha256": "0" * 64},
                "calibration": calibration,
                "sha256": fingerprint(calibration),
            }
        )
    )
    with pytest.raises(ValueError, match="Stale Delta calibration"):
        require_terminal_dense(tmp_path, identity, stage, config, calibrate=False)
    receipt.write_text(
        json.dumps(
            {
                "contract": contract,
                "calibration": calibration,
                "sha256": fingerprint(calibration),
            }
        )
    )
    require_terminal_dense(tmp_path, identity, stage, config, calibrate=False)


def test_walltime_inherits_slurm_deadline_and_cli_can_override(monkeypatch):
    monkeypatch.delenv("ASPD_JOB_DEADLINE_EPOCH", raising=False)
    monkeypatch.setenv("SLURM_JOB_END_TIME", "2000000000")
    assert Walltime(SimpleNamespace(), "cpu").deadline == 2_000_000_000
    monkeypatch.setenv("ASPD_JOB_DEADLINE_EPOCH", "1000000000")
    assert Walltime(SimpleNamespace(), "cpu").deadline == 1_000_000_000
    assert Walltime(SimpleNamespace(deadline_epoch=123), "cpu").deadline == 123


def test_review_can_reuse_native_behavior_when_only_window_changed(tmp_path):
    original = Path("configs/llama_four_aspd/legacy_partitioned/main100m.json")
    generation, selected = tmp_path / "preregistered.json", tmp_path / "selected.json"
    generation.write_bytes(original.read_bytes())
    selected.write_text(json.dumps(json.loads(original.read_text()) | {"layer_start": 13}))
    evidence = {"generation_config": {"file": generation.name, "sha256": digest(generation)}}
    verify_behavior_config(digest(generation), selected, evidence, tmp_path)
    with pytest.raises(ValueError, match="exact generation config"):
        verify_behavior_config(digest(generation), selected, {}, tmp_path)
    with pytest.raises(ValueError, match="differs from its approved archive"):
        verify_behavior_config("0" * 64, selected, evidence, tmp_path)
    selected.write_text(json.dumps(json.loads(selected.read_text()) | {"seed": 123}))
    with pytest.raises(ValueError, match="beyond the selected layer window"):
        verify_behavior_config(digest(generation), selected, evidence, tmp_path)
