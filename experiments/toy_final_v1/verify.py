"""Independent outcome, paired-comparison and overflow recount."""
import numpy as np
import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_recipient_adaptation_v1.verify import arrays
from experiments.toy_transplant_ceiling_v1.eval import factorial, stratified
from experiments.toy_transplant_ceiling_v1.study import read_case
from experiments.toy_transplant_ceiling_v1.verify import check_rows, scores
from experiments.toy_transplant_robust_v1.verify import matched_geometry

from .run import ARMS, HERE, decision, initialize, overflow_identity


def verify(raw, archive, weak):
    torch.set_num_threads(4)
    frozen, result = (load_json(raw / f"{k}.json") for k in ("freeze", "result"))
    assert not frozen["smoke"] and frozen["seed"] == 3003
    assert result["weights_rechecked"] and sha256(raw / "freeze.json") == result["freeze_sha256"]
    assert frozen["fixed_policy"] == {"12": "incumbent", "13–16": "chain_with_positions"}
    assert sha256(HERE / "PROTOCOL.md") == frozen["protocol_sha256"]
    data, _, seen, history = initialize(archive, weak)
    assert history == frozen["history"]
    cases, prediction = {}, {}
    for part, expected in frozen["inputs"].items():
        path = raw / f"{part}_inputs.npz"
        assert sha256(path) == expected
        cases[part] = case = read_case(path)
        check_rows(data, case, seen, "confirmation", reverse=part == "general")
        name = f"{part}_predictions.npz"
        assert sha256(raw / name) == result["hashes"][name]
        prediction[part] = scores(arrays(raw / name), ARMS)
        for arm in ARMS:
            r = prediction[part][arm]
            assert np.array_equal(r["overflow"].argmax(-1), r["digits"][..., 0])
        audit = result["norms"][part]
        for f in ("expected_active", "nominal_norm_sum"):
            assert audit["hybrid"][f] == audit["random"][f]
        for a in ("hybrid", "random"):
            assert audit[a]["within_1pct"] == audit[a]["expected_active"]
    assert np.array_equal(np.bincount(cases["general"]["category"]), [1024] * 7)
    matched_geometry(cases["matched"], 512)
    recount = {part: overflow_identity(arms) for part, arms in prediction.items()}
    assert recount == result["identity"] and all(row["all_bit_exact"] for row in recount.values())
    pairs = [key.split("_vs_") for key in result["general"]]
    assert stratified(cases["general"], prediction["general"], pairs) == result["general"]
    assert factorial(cases["matched"], prediction["matched"], "hybrid") == result["matched"]
    assert decision(result["general"], result["matched"], recount) == result["verdict"]
    return {"status": "PASS", "execution_commit": frozen["source_commit"], "frozen_artifacts_verified": True,
            "paired_statistics_recounted": True, "historical_and_current_inputs_disjoint": True,
            "general_n": len(cases["general"]["tokens"]), "matched_tuples": len(cases["matched"]["orientation"]),
            "overflow_bit_exact_on": sum(row["inputs"] for row in recount.values()),
            "hybrid_and_random_magnitudes_verified": True}
