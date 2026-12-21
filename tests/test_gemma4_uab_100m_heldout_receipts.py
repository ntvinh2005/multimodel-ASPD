"""Regression checks for the inherited UAB AuxK canary and exact 100M replay."""

import pytest

from aspd.multimodel.cli.evaluate_gemma4_em_pilot import (
    UAB_100M_EVAL_REPLAY,
    matches_uab_100m_eval_replay,
    verify_staged_auxk_receipt,
)
from aspd.multimodel.v3.uab_aspd import UAB_ARM


def evidence():
    canary = {"git_sha": "original_canary", "arm": UAB_ARM, "status": "PASS"}
    resume = {
        "source_git_sha": "50m_training",
        "source_step": 6104,
        "source_checkpoint_manifest_sha256": "50m_manifest",
        "auxk_sha256": "verified_canary",
    }
    parent = {
        "arm": UAB_ARM,
        "status": "PASS",
        "git_sha": "50m_training",
        "optimizer_steps": 6104,
        "checkpoint_manifest_sha256": "50m_manifest",
        "auxk_canary_sha256": "verified_canary",
        "dictionary_health": {"passed": True},
    }
    return canary, resume, parent


def test_verified_50m_parent_binds_canary_that_predates_its_training_commit():
    canary, resume, parent = evidence()
    verify_staged_auxk_receipt(
        canary,
        "verified_canary",
        arm=UAB_ARM,
        training_git_sha="100m_training",
        resume=resume,
        source_auxk_sha="verified_canary",
        parent_heldout=parent,
    )


@pytest.mark.parametrize(
    "field",
    [
        "auxk_canary_sha256",
        "git_sha",
        "checkpoint_manifest_sha256",
        "optimizer_steps",
        "status",
        "arm",
    ],
)
def test_rejects_inconsistent_50m_parent(field):
    canary, resume, parent = evidence()
    parent[field] = "changed"
    with pytest.raises(PermissionError, match="active AuxK"):
        verify_staged_auxk_receipt(
            canary,
            "verified_canary",
            arm=UAB_ARM,
            training_git_sha="100m_training",
            resume=resume,
            source_auxk_sha="verified_canary",
            parent_heldout=parent,
        )


def test_original_checks_still_apply_without_qualified_parent():
    canary, resume, _ = evidence()
    verify_staged_auxk_receipt(
        canary, "verified_canary", arm=UAB_ARM, training_git_sha="original_canary"
    )
    with pytest.raises(PermissionError, match="active AuxK"):
        verify_staged_auxk_receipt(
            canary,
            "verified_canary",
            arm=UAB_ARM,
            training_git_sha="100m_training",
            resume=resume,
            source_auxk_sha="verified_canary",
        )


def test_eval_code_change_is_scoped_to_the_verified_checkpoint_and_evidence():
    _, _, parent = evidence()
    report = {
        "git_sha": UAB_100M_EVAL_REPLAY["training_git_sha"],
        "mode": "pilot",
        "optimizer_steps": 12208,
        "slurm_job_id": "56156867",
        "delta_aspd": {"arm": UAB_ARM},
    }
    matchers = [
        UAB_100M_EVAL_REPLAY["checkpoint_manifest_sha256"],
        UAB_100M_EVAL_REPLAY["report_sha256"],
        UAB_100M_EVAL_REPLAY["evidence_sha256"],
        parent,
    ]
    assert matches_uab_100m_eval_replay(report, *matchers)
    for index, wrong in enumerate(("substitute", "substitute", "substitute", None)):
        wrong_args = matchers.copy()
        wrong_args[index] = wrong
        assert not matches_uab_100m_eval_replay(report, *wrong_args)
    for field, value in (
        ("slurm_job_id", "56099551"),
        ("optimizer_steps", 6104),
        ("mode", "preflight"),
        ("git_sha", "other_trainer"),
    ):
        assert not matches_uab_100m_eval_replay({**report, field: value}, *matchers)
