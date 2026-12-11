import json
from pathlib import Path

import pytest

from aspd.multimodel.cli.authorize_experiment_c_pile_pilot import (
    SCHEMA,
    STAGES,
    STORAGE_CEILING,
    bind_approval,
)
from aspd.multimodel.v3.experiment_c import ExperimentC, sha256

CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/multimodel/aspd_v3/experiment_c_olmo_milsub.yaml"
)


@pytest.mark.parametrize("change", [None, "arm", "steps", "hash", "cap"])
def test_pile_pilot_approval_stays_stage_and_corpus_bound(tmp_path, change):
    config = ExperimentC.load(CONFIG)
    git_sha = "a" * 40
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps({
        "related_order_pilot": {"arm": "interleaved" if change == "arm" else "pile_control"}
    }))
    static = tmp_path / "static.json"
    static.write_text(json.dumps({
        **dict.fromkeys(("source_verification", "alignment", "c0", "c1"), {}),
        "dataset": {"path": str(dataset), "sha256": sha256(dataset)},
    }))
    scope = tmp_path / "scope.json"
    scope.write_text(json.dumps({
        "schema_version": SCHEMA,
        "experiment": config.experiment_family,
        "git_sha": git_sha,
        "config_file_sha256": sha256(CONFIG),
        "scientific_configuration_sha256": config.fingerprint(),
        "static_evidence_sha256": sha256(static),
        "arm": "pile_control",
        "optimizer_steps": [4, 500, 61036] if change == "steps" else list(STAGES),
        "project_storage_ceiling_bytes": STORAGE_CEILING + (1 if change == "cap" else 0),
        "approved_request": "Fixture Pile pilot",
        "researcher_reply": "Fixture approval",
    }))
    checksum = "0" * 64 if change == "hash" else sha256(scope)
    if change is None:
        actual, _ = bind_approval(CONFIG, static, scope, git_sha, checksum)
        assert actual.fingerprint() == config.fingerprint()
    else:
        with pytest.raises(PermissionError):
            bind_approval(CONFIG, static, scope, git_sha, checksum)
