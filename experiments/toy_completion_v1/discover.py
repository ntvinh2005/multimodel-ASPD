"""Select arithmetic feature candidates without reading model-membership labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .audit import git_sha, sha256, write_json
from .cases import matched_cases
from .core import frozen_gates, legacy_modules


def tensor_state_sha(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(str((tuple(value.shape), value.dtype)).encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def binary_auroc_from_counts(positive_fires, negative_fires, positives, negatives):
    if positives < 10 or negatives < 10:
        return torch.full_like(positive_fires, float("nan"), dtype=torch.float64)
    return .5 * (1 + positive_fires / positives - negative_fires / negatives)


def norm_state_sha(norm):
    flat = {f"{key}/{part}": value for key, values in norm.items()
            for part, value in zip(("mean", "scale"), values, strict=True)}
    return tensor_state_sha(flat)


@torch.no_grad()
def select_candidates(world, enc, S0, code_root, data, *, per_digit, seed, excluded_ids=(), score_sink=None):
    """Pure functional association with shared gates; no stage0/Gamma/group labels."""
    candidates, case_records = {}, []
    seen = set(excluded_ids)
    for arm, chain, digits in (("one_step_carry", 0, range(2, 7)),
                               ("carry_propagation", 1, range(3, 7))):
        counts = {p: [torch.zeros(enc[p].C, dtype=torch.float64),
                       torch.zeros(enc[p].C, dtype=torch.float64), 0, 0] for p in world.sites}
        for digit in digits:
            cases = matched_cases(code_root, data, per_digit, digit, chain, "discovery",
                                  seed + 100 * chain + digit, excluded_ids=seen)
            seen.update(i for row in cases["input_ids"] for i in row)
            case_records.append(dict(arm=arm, digit=digit, chain_length=chain,
                                     **{k: v.tolist() if isinstance(v, torch.Tensor) else v
                                        for k, v in cases.items() if k not in {"digit", "chain_length"}}))
            for key in ("ER", "EC", "ES"):
                D, E = cases["D"], cases[key]
                label = data.variables(D, E)["c"][:, digit].bool()
                tokens = data.tokens(D, E).to(world.dev)
                for start in range(0, len(tokens), 128):
                    gates = frozen_gates(world, enc, S0, tokens[start:start + 128])
                    y = label[start:start + 128]
                    for site, gate in gates.items():
                        g = gate[:, data.qpos(digit)].cpu().double()
                        counts[site][0] += g[y].sum(0)
                        counts[site][1] += g[~y].sum(0)
                        counts[site][2] += int(y.sum())
                        counts[site][3] += int((~y).sum())
        rows = []
        if score_sink is not None:
            score_sink[arm] = {}
        for site, (pos, neg, np, nn) in counts.items():
            au = binary_auroc_from_counts(pos, neg, np, nn)
            strength = torch.maximum(au, 1 - au)
            if score_sink is not None:
                score_sink[arm][site] = strength.tolist()
            for feature in ((strength >= .9) & (pos + neg >= 20)).nonzero().flatten().tolist():
                rows.append(dict(site=site, feature=feature,
                                 orientation="carry_present" if au[feature] >= .5 else "carry_absent",
                                 binary_gate_auroc=float(strength[feature]),
                                 positive_contexts=np, negative_contexts=nn,
                                 positive_firings=int(pos[feature]), negative_firings=int(neg[feature])))
        candidates[arm] = rows
    return candidates, case_records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--code-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, help="optional preserved archive checkpoint; no new training")
    p.add_argument("--per-digit", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026122803)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--technical-smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.per_digit < 128 and not a.technical_smoke:
        raise SystemExit("a smaller selector run must be explicitly marked technical smoke")
    if a.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise SystemExit("exactly one allocated GPU must be visible")
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    a.out.mkdir(parents=True)
    _, EV = legacy_modules(a.code_root)
    import data
    source = a.checkpoint or a.archive_root / "runs/nat_v1/nat_h3b_outsite_C1024_K32_s0/state.pt"
    source = source.resolve()
    expected = {e["path"]: e for e in json.loads((a.archive_root / "ARCHIVE_MANIFEST.json").read_text())["entries"]}
    assert sha256(source) == expected[source.relative_to(a.archive_root).as_posix()]["sha256"]
    source_models = {str(path): sha256(path) for path in sorted(source.parent.parent.glob('model_*.pt'))}
    assert len(source_models) == 10
    for path, digest in source_models.items():
        assert digest == expected[Path(path).relative_to(a.archive_root).as_posix()]['sha256']
    st, world, enc, _, _ = EV.load_state(str(source.parent.parent), str(source), torch.device(a.device))
    assert st["args"].get("gate_mode", "shared") == "shared"
    associations = {}
    candidates, cases = select_candidates(world, enc, st["S0"], a.code_root, data,
                                         per_digit=a.per_digit, seed=a.seed, score_sink=associations)
    write_json(a.out / "discovery_cases.json", cases)
    manifest = dict(schema_version=1, analysis_git_commit=git_sha(), source_checkpoint=str(source),
                    source_checkpoint_sha256=sha256(source), encoder_sha256=tensor_state_sha(st["enc"]),
                    source_models_sha256=source_models, population=source.parent.parent.name,
                    normalization_sha256=norm_state_sha(st["norm"]), initial_models=st["S0"], sites=list(world.sites),
                    C_per_site=st["args"]["C"], K_per_site=st["args"]["K"],
                    tokenizer="archived data.py: digits 0..9, +=10, ==11, ?=12",
                    tokenizer_code_sha256=sha256(a.code_root / "data.py"),
                    code_sha256=sha256(a.code_root / "pipeline.py"),
                    counterfactual_generator_sha256=sha256(a.code_root / "head_message.py"),
                    discovery_cases_sha256=sha256(a.out / "discovery_cases.json"),
                    split="discovery", seed=a.seed, inputs_per_digit=a.per_digit,
                    selection="binary functional association >= .9; at least 20 query firings; all qualifying features",
                    model_membership_labels_used=False, confirmation_inputs_used=False,
                    split_policy="recipient, changed donor and same-carry donor all in discovery",
                    candidate_status="TECHNICAL_SMOKE" if a.technical_smoke else "CANDIDATE_NOT_CAUSALLY_VALIDATED",
                    candidates=candidates, gate_function_associations=associations)
    write_json(a.out / "candidates.json", manifest)
    (a.out / "CANDIDATES.sha256").write_text(sha256(a.out / "candidates.json") + "  candidates.json\n")
    print(json.dumps({arm: len(rows) for arm, rows in candidates.items()}), flush=True)
    print("SEALED: discovery candidates; no model membership labels or confirmation inputs read", flush=True)


if __name__ == "__main__":
    main()
