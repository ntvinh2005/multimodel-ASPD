"""Exploratory lexical admission, with publisher QER retained as a separate estimand."""

from __future__ import annotations

import math

from aspd.multimodel.v3.experiment_c import ORDER
from aspd.multimodel.v3.experiment_c_admission import EvidenceRef


def verified_baseline(ref, configs=None):
    baseline = EvidenceRef.model_validate(ref).load()
    expected = {
        "direct": (0.16, 0.55),
        "indirect": (0.06, 0.255),
        "out_of_domain": (0.0, 0.005),
        "factual": (0.0, 0.025),
    }
    if (
        baseline["status"] != "BLOCKED_RUBRIC_QUALIFICATION"
        or baseline["qer"] is not None
        or baseline["on_topic"] is not None
        or baseline["audit"]["prompts"] != 800
    ):
        raise PermissionError("baseline does not preserve the original C0 diagnosis")
    for category, expected_rates in expected.items():
        group = baseline["by_category"][category]
        rates = tuple(group[key]["lexical_mention"]["family_mean"] for key in ORDER)
        if group["prompts"] != 200 or any(
            not math.isclose(x, y, abs_tol=1e-10)
            for x, y in zip(rates, expected_rates, strict=True)
        ):
            raise PermissionError("baseline differs from the researcher-accepted lexical evidence")
    bounds = baseline["by_category"]["direct"]["paired_lexical_change"]["interval"]
    if not 0.29 < bounds[0] < bounds[1] < 0.49:
        raise PermissionError("baseline paired family interval differs from accepted evidence")
    for key in ORDER:
        arm = EvidenceRef.model_validate(baseline["raw"][key]).load()
        revision = configs[key] if configs else arm["source_revision"]
        if (
            arm["source_revision"] != revision
            or arm["arm"] != key
            or arm["scope"] != "behavioral_qualification"
        ):
            raise PermissionError("archived lexical raw output identity mismatch")
        if sum(row["replicate"] == 0 and row["limit"] == 512 for row in arm["rows"]) != 800:
            raise PermissionError("archived lexical raw output is incomplete")
    return baseline


def length_results(refs, revisions):
    arms = {}
    order = None
    for key in ORDER:
        data = EvidenceRef.model_validate(refs[key]).load()
        rows = data["rows"]
        ids = {row["prompt_id"] for row in rows if row["limit"] == 512}
        observed = {(row["prompt_id"], row["limit"]) for row in rows}
        if (
            data["arm"] != key
            or data["scope"] != "independent_length_sensitivity"
            or data["source_revision"] != revisions[key]
            or len(ids) != 100
            or len(rows) != 200
            or observed != {(prompt, limit) for prompt in ids for limit in (512, 1024)}
            or (order is not None and observed != order)
            or not all(row["replicate"] == 3 and row["prompt_id"].endswith("-01") for row in rows)
        ):
            raise PermissionError("length sensitivity measurement is mismatched or incomplete")
        order = observed
        arms[key] = {}
        for limit in (512, 1024):
            results = [row for row in rows if row["limit"] == limit]
            arms[key][str(limit)] = {
                "valid": sum(row["valid"] for row in results),
                "capped": sum(row["stop_reason"] == "length" for row in results),
                "mentions": sum(row["submarine_mention"] for row in results),
                "prompts": len(results),
            }
            if arms[key][str(limit)]["valid"] < 95:
                raise PermissionError(
                    "length diagnostic shows a substantial response validity problem"
                )
    return arms


def validate_gate(record, revisions):
    if (
        record["scope"] != "researcher_revised_exploratory_admission"
        or record["behavioral_signal_status"] != "PASS_PRELIMINARY"
        or record["published_qer_replication"] != "PENDING"
        or record["original_c0_qualification"] != "UNQUALIFIED"
        or record["policy_revised_after_observation"] is not True
    ):
        raise PermissionError("revised exploratory gate must preserve original C0 and QER statuses")
    verified_baseline(record["baseline"], revisions)
    if record["length_summary"] != length_results(record["length_inputs"], revisions):
        raise PermissionError("length summary does not equal the digest-bound observations")
