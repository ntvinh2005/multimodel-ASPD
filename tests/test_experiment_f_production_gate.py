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
from aspd.multimodel.llama_four.review import check_training_authority
from aspd.multimodel.llama_four.run import require_main_calibration, run
from aspd.multimodel.llama_four.settings import EXPLORATORY, PRODUCTION, Settings
from tests.test_experiment_f_remediation import (
    ANNOTATORS,
    POLICY,
    behavioral_fixture,
    fixture_annotations,
)

CFG = Path("configs/llama_four_aspd/experiment_f/main100m_exploratory.json")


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
