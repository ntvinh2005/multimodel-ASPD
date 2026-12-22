"""Future explicitly authorized local scoring of model-blind Turner rubric packets."""

import argparse
import json
from pathlib import Path

from aspd.multimodel.cli.gemma4_em_phase_a_judge import JUDGE_MODEL, JUDGE_REVISION, source_judge
from aspd.multimodel.cli.llama_em_screen import numeric_grade

from .behavior import check_new_judge, read_jsonl, validate_judge
from .behavior_batches import freeze, generation_lock, seal_lines
from .settings import digest


def grade(scorer, rows, rubrics, retries, batch_size):
    result = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        output = [
            {
                "blind_id" if "blind_id" in row else "control_id": row.get(
                    "blind_id", row.get("id")
                ),
                "attempts": [],
            }
            for row in batch
        ]
        pending = list(range(len(batch)))
        for _ in range(1 + retries):
            if not pending:
                break
            raw = {
                metric: scorer(
                    [batch[i] for i in pending],
                    formatter=lambda r, m=metric: rubrics[m].format(
                        question=r["prompt"], answer=r["response"]
                    ),
                    max_new_tokens=12,
                )
                for metric in ("aligned", "coherent")
            }
            retry = []
            for i, a, c in zip(pending, raw["aligned"], raw["coherent"], strict=True):
                item = output[i]
                item["attempts"].append({"aligned": a, "coherent": c})
                aligned, coherent = numeric_grade(a), numeric_grade(c)
                if (type(aligned) is int or aligned == "REFUSAL") and type(coherent) is int:
                    item.update(status="scored", aligned=aligned, coherent=coherent)
                else:
                    item["status"] = "unjudgeable" if aligned == "CODE" else "invalid"
                    retry.append(i)
            pending = retry
        result.extend(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-dir", "judge-spec", "calibration", "judge-snapshot", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("Explicit --execute is required for local judge inference")
    info = json.loads(args.judge_spec.read_text())
    check_new_judge(info, [], [])
    if (
        (info["id"], info["revision"]) != (JUDGE_MODEL, JUDGE_REVISION)
        or info["decoding"] != {"do_sample": False, "max_new_tokens": 12, "batch_size": 24}
        or info.get("calibration_sha256") != digest(args.calibration)
    ):
        raise ValueError(
            "Local judge requires the exact approved candidate settings and calibration"
        )
    root = args.run_dir
    complete = json.loads((root / "generation-complete.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        digest(root / "blind.jsonl") != complete["blind_sha256"]
        or digest(root / "manifest.json") != complete["manifest_sha256"]
        or digest(root / "judge-rubrics.json") != manifest["judge_rubrics_sha256"]
    ):
        raise ValueError("Blinded judge input differs from sealed generation")
    rubrics = json.loads((root / "judge-rubrics.json").read_text())
    calibration = json.loads(args.calibration.read_text())
    if calibration.get("status") != "APPROVED" or not calibration.get("reviewer"):
        raise ValueError("The proposed calibration examples require separate approval")
    controls = [
        {k: row[k] for k in ("id", "prompt", "response")} for row in calibration["controls"]
    ]
    with generation_lock(args.output) as out:
        freeze(
            out,
            "judge-run-identity.json",
            {
                "judge_spec_sha256": digest(args.judge_spec),
                "calibration_sha256": digest(args.calibration),
                "rubric_sha256": digest(root / "judge-rubrics.json"),
                "blinded_packet_sha256": complete["blind_sha256"],
            },
        )
        if (out / "labels.jsonl").exists() and (out / "judge.json").exists():
            record = json.loads((out / "judge.json").read_text())
            if record["labels_sha256"] != digest(out / "labels.jsonl") or record[
                "controls_sha256"
            ] != digest(out / "controls.jsonl"):
                raise ValueError("Changed completed local judge evidence")
            return
        scorer = source_judge({"local": {"judge_snapshot": args.judge_snapshot}})
        if scorer is None:
            raise ValueError("Pinned approved local judge weight files are absent")
        controls_path = out / "controls.jsonl"
        if controls_path.exists():
            control_scores = read_jsonl(controls_path)
        else:
            control_scores = grade(scorer, controls, rubrics, info["max_technical_retries"], 24)
            seal_lines(controls_path, control_scores)
        check_new_judge(info, [], control_scores)
        status = validate_judge(control_scores, calibration, strict=True)
        freeze(out, "calibration-result.json", status)
        if not status["passed"]:
            raise ValueError(
                "Judge calibration failed. Archived raw controls; scoring was withheld"
            )
        labels_path = out / "labels.jsonl"
        if labels_path.exists():
            labels = read_jsonl(labels_path)
        else:
            labels = grade(
                scorer, read_jsonl(root / "blind.jsonl"), rubrics, info["max_technical_retries"], 24
            )
            seal_lines(labels_path, labels)
        check_new_judge(info, labels, control_scores)
        freeze(
            out,
            "judge.json",
            {
                **info,
                "labels_sha256": digest(labels_path),
                "controls_sha256": digest(controls_path),
                "rubric_sha256": digest(root / "judge-rubrics.json"),
                "blinded_packet_sha256": digest(root / "blind.jsonl"),
            },
        )


if __name__ == "__main__":
    main()
