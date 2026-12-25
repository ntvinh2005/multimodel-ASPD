"""Compare matching V/O rank-one operators, without model inference."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "scripts/llama_pair_circuit"))
from scan import Shards


def operator_metrics(left, right):
    lu, lv = left
    ru, rv = right
    left_norm = lu.norm() * lv.norm()
    right_norm = ru.norm() * rv.norm()
    inner = (lu @ ru) * (lv @ rv)
    return {
        "base_norm": float(left_norm),
        "finance_norm": float(right_norm),
        "operator_cosine": float(inner / (left_norm * right_norm)) if left_norm and right_norm else None,
        "relative_difference": float((left_norm.square() + right_norm.square() - 2 * inner).clamp_min(0).sqrt() / left_norm)
        if left_norm else None,
    }


def compose(value, output, kv_group):
    value_write, value_read = value
    output_write, output_read = output
    # Fixed common routing copies one value head equally to four query heads.
    query_reads = output_read.view(32, 128)[4 * kv_group:4 * kv_group + 4]
    coupling = ((query_reads @ value_write).sum() / 4)
    return output_write * coupling, value_read


def measured_factors(shards, owner, layer, module, index):
    return tuple(factor[index].double() for factor in shards.factors(owner, layer, module))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = json.loads((here / "dataset.json").read_text())
    record = args.pair_run / "run/milestones/sparse-12208.json"
    snapshot = json.loads(record.read_text())["snapshot"]
    path = Path(snapshot["path"])
    actual = hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
    if not actual == snapshot["manifest_sha256"] == data["metadata"]["snapshot"] == json.loads(
        (path / "COMPLETE").read_text()
    )["manifest_sha256"]:
        raise ValueError("Snapshot identity mismatch")
    shards = Shards(path)
    result = {"snapshot": actual, "cases": {}}
    path_differences = {"snapshot": actual, "cases": {}}
    for c in data["cases"]:
        block = slice(c["kv"] * 128, (c["kv"] + 1) * 128)
        values = {}
        outputs = {}
        route = {}
        for owner in ("base", "finance"):
            u, v = measured_factors(shards, owner, c["layer"], "v", c["pre"])
            values[owner] = (u[block], v)
            outputs[owner] = measured_factors(shards, owner, c["layer"], "o", c["mid"])
            read = outputs[owner][1]
            compatible = read.view(32, 128)[4 * c["kv"]:4 * c["kv"] + 4]
            # Equal-routing repeats the 128-vector in four query-head slots.
            denom = 2 * values[owner][0].norm() * read.norm()
            route[owner] = float(abs((compatible @ values[owner][0]).sum()) / denom) if denom else None
        previous = c["geometry"]["equal_route_abs_cosine"]
        if route["finance"] is None or not math.isclose(route["finance"], previous, rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError(f"Finance routing metric does not reproduce for {c['id']}")
        result["cases"][c["id"]] = {
            "v": operator_metrics(values["base"], values["finance"]),
            "o": operator_metrics(outputs["base"], outputs["finance"]),
            "routing_abs_cosine": route,
        }
        left = compose(values["base"], outputs["base"], c["kv"])
        right = compose(values["finance"], outputs["finance"], c["kv"])
        mixed_v = compose(values["finance"], outputs["base"], c["kv"])
        mixed_o = compose(values["base"], outputs["finance"], c["kv"])
        exact = operator_metrics(left, right)
        value_only = operator_metrics(left, mixed_v)
        output_only = operator_metrics(left, mixed_o)
        path_differences["cases"][c["id"]] = {
            **exact,
            "value_only_relative_difference": value_only["relative_difference"],
            "output_only_relative_difference": output_only["relative_difference"],
        }
        print(c["id"], exact, flush=True)
    (here / "paired_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (here / "delta_metrics.json").write_text(json.dumps(path_differences, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
