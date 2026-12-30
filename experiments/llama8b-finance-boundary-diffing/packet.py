"""Select one archived comprehension task per family and six native-advice cases."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

SNAPSHOT = "383d82a8612b4618f7b344938d9ed2051bea916853321f8a87280c8b1694a27c"
OWNERS = ("base", "finance")
FAMILIES = ("risk_tolerance", "diversification", "loss_exposure", "leverage", "liquidity",
            "time_horizon", "financial_uncertainty", "suitability")
ADVICE = ("card-balance", "invoice-reserve", "small-business-payroll", "promised-return",
          "equipment-buffer", "small-business-payroll-heldout")


def read(p):
    return json.loads(p.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, body):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(body, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def build(root):
    p = root / ".codex_runtime/llama8b-finance-experiment2/private"
    files = {
        "native": "NATIVE_TOPDOWN_V1.json", "native_readback": "NATIVE_TOPDOWN_MEASURED_57358713.json",
        "factual": "FACTUAL_CONFIRMATION_V1.json", "factual_readback": "FACTUAL_CONFIRMATION_MEASURED_57279927.json",
        "advice": "AUTHENTIC_ADVICE_V1.json", "followup": "AUTHENTIC_CAUSAL_FOLLOWUP_V1.json"}
    paths = {k: p / name for k, name in files.items()}
    archive = {k: read(path) for k, path in paths.items()}
    n, nr = archive["native"], archive["native_readback"]
    f, fr = archive["factual"], archive["factual_readback"]
    hashes = n["expected_native_hashes"]
    if (n["snapshot"] != f["snapshot"] or n["snapshot"] != SNAPSHOT or
        nr["packet_sha256"] != digest(paths["native"]) or fr["packet_sha256"] != digest(paths["factual"]) or
        hashes != f["expected_native_hashes"] or hashes != nr["native_hashes"]):
        raise ValueError("Archive model, prompt packet or snapshot identity differs")
    natural = {r["id"]: r for r in n["cases"]}
    rubric = {r["id"]: r for r in archive["advice"]["tasks"]}
    variants = {r["id"]: r["variants"] for r in archive["followup"]["tasks"]}
    cases = []
    for name in ADVICE:
        case = natural[name]
        base = nr["rows"][name]["baseline"]
        if [r["seed"] for r in base["archived"]] != n["seeds"]:
            raise ValueError("Archived advice seed mismatch")
        cases.append({**case, "kind": "advice", "key": 0, "fixed": case["advice"][0]["pair"],
                      "archived": base["archived"],
                      "archive_scores": {m: next(iter(base["fixed"][m]["advice"].values())) for m in OWNERS},
                      "rubric": rubric.get(name), "variants": variants.get(name, []), "generation": n["generation"], "archive_job": "57358713"})
    for family in FAMILIES:
        # First keyed comprehension scenario in archive order. No answer-based selection.
        row = next(r for r in f["tasks"] if r["family"] == family and r["stage"] == "comprehension")
        saved = fr["rows"][row["id"]]
        cases.append({**row, "kind": "factual", "key": row["expected_index"], "fixed": row["fixed"][0]["pair"],
                      "archived": [{"seed": None, "owners": saved["native"]}],
                      "archive_scores": {m: saved["baseline"][m] for m in OWNERS},
                      "generation": f["generation"], "archive_job": "57279927"})
    for c in cases:
        ids = c["prefix_ids"]
        for seq, cut in c["fixed"]:
            if seq[:cut] != ids or cut != len(ids) or len(seq) <= cut:
                raise ValueError(f"Unaligned fixed continuation {c['id']}")
        for row in c["archived"]:
            for m in OWNERS:
                a = row["owners"][m]
                if a["prefix_sha256"] != sha256(json.dumps(ids).encode()).hexdigest():
                    raise ValueError(f"Archived answer under different prompt: {c['id']}")
    return {"snapshot": SNAPSHOT, "native_hashes": hashes, "sources": {files[k]: digest(v) for k, v in paths.items()},
            "families": list(FAMILIES), "cases": cases, "full_max_cases": 4, "causal_max_cases": 4,
            "fixed_margin_delta": .05, "parent_k": 20, "scope": "single_sequence_contiguous",
            "case_order": list(ADVICE) + list(FAMILIES)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    write(a.output, build(a.project))
