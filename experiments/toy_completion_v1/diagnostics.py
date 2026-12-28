"""Phase 1 diagnostics on existing checkpoints; no training or candidate selection."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .audit import git_sha, sha256, write_json
from .core import frozen_codes, legacy_modules, matrix_edit


def accuracy_interval(values, seed=2801):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = [values[rng.integers(len(values), size=len(values))].mean() for _ in range(2000)]
    return dict(mean=float(values.mean()), ci95=np.quantile(samples, [.025, .975]).tolist(),
                independent_inputs=len(values))


def moments(x, error):
    x, error = x.double(), error.double()
    return dict(n=len(x), sum=x.sum(0).cpu(), energy=float(x.square().sum()),
                error=float(error.square().sum()))


def merge_moments(a, b):
    if a is None:
        return b
    return dict(n=a["n"] + b["n"], sum=a["sum"] + b["sum"],
                energy=a["energy"] + b["energy"], error=a["error"] + b["error"])


def summarize_moments(m):
    variance = m["energy"] - float(m["sum"].square().sum()) / m["n"]
    return dict(n_vectors=m["n"], error_sse=m["error"], target_energy=m["energy"],
                target_centered_sse=variance,
                fvu=m["error"] / variance if variance > 1e-8 * m["energy"] else None,
                relative_squared_error=m["error"] / max(1e-12, m["energy"]))


@torch.no_grad()
def diagnose(P, world, enc, dec, comps, S0, x, inp, model, *, batch_size, detailed):
    tap = world.taps[model]
    all_mats = frozenset(tap.mats)
    selections = {"native": frozenset(), "all": all_mats}
    if detailed:
        selections.update({f"only/L{layer}/{matrix}": frozenset([(layer, matrix)]) for layer, matrix in tap.mats})
        selections.update({f"restore/L{layer}/{matrix}": all_mats - {(layer, matrix)} for layer, matrix in tap.mats})
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            selections[f"kind/{name}"] = frozenset(j for j in tap.mats if j[1] == name)
    correct = {key: [] for key in selections}
    internal, activations, output_projection = {}, {}, {}
    gate_counts = {p: torch.zeros(enc[p].C, dtype=torch.float64) for p in world.sites}
    gates_digest = hashlib.sha256()
    W = tap.net.lm_head.weight.float() * tap.net.model.norm.weight.float()[None]
    W = W - W.mean(0)
    u, singular, _ = torch.linalg.svd(W.T, full_matrices=False)
    basis = u[:, singular > singular.max() * 1e-6]
    for start in range(0, len(x), batch_size):
        xx = x[start:start + batch_size]
        subinp = {k: v[start:start + len(xx)] for k, v in inp.items()}
        own = world.task.own(subinp, tap.spec)
        codes = frozen_codes(world, enc, S0, xx)
        gates = {p: code > 0 for p, code in codes.items()}
        for p, g in gates.items():
            gate_counts[p] += g.sum((0, 1)).cpu()
            gates_digest.update(g.cpu().contiguous().numpy().tobytes())
        clean, res, xy = tap.run(xx, want_xy=True)
        q = world.task.QUERY
        for p in world.sites:
            D = tap.site_d(p)
            target = world.target(res[p], D)
            rec = dec.out(model, p, codes[p].reshape(-1, enc[p].C))
            for layer in range(tap.L):
                sl = slice(layer * D, (layer + 1) * D)
                for scope, index in (("all", slice(None)), ("query", q)):
                    t = target[:, sl].view(len(xx), xx.shape[1], D)[:, index].reshape(-1, D)
                    e = (target[:, sl] - rec[:, sl]).view(len(xx), xx.shape[1], D)[:, index].reshape(-1, D)
                    key = f"{p}/L{layer}/{scope}"
                    activations[key] = merge_moments(activations.get(key), moments(t, e))
        for label, selected in selections.items():
            lg = clean if not selected else tap.run(xx, edit=matrix_edit(comps, model, world.site_of, gates, selected))[0]
            correct[label].extend((lg[:, q].argmax(-1) == own).float().mean(1).cpu().tolist())
        for matrix in tap.mats:
            X, Y = xy[matrix]
            p = world.site_of[matrix[1]]
            Yhat = comps.yhat(model, matrix, X.float(), gates[p].reshape(-1, enc[p].C).float())
            err = Y.float() - Yhat
            for scope, target, error in (("all", Y, err),
                                          ("query", Y.view(len(xx), xx.shape[1], -1)[:, q].reshape(-1, Y.shape[-1]),
                                           err.view(len(xx), xx.shape[1], -1)[:, q].reshape(-1, Y.shape[-1]))):
                key = f"L{matrix[0]}/{matrix[1]}/{scope}"
                internal[key] = merge_moments(internal.get(key), moments(target, error))
            if matrix == (tap.L - 1, "down_proj"):
                err_q = err.view(len(xx), xx.shape[1], -1)[:, q].reshape(-1, err.shape[-1])
                y_q = Y.view(len(xx), xx.shape[1], -1)[:, q].reshape(-1, Y.shape[-1]).float()
                for name, value in (("error_in_logit_contrast_subspace", (err_q @ basis).square().sum()),
                                     ("total_error", err_q.square().sum()),
                                     ("target_in_logit_contrast_subspace", (y_q @ basis).square().sum()),
                                     ("total_target", y_q.square().sum())):
                    output_projection[name] = output_projection.get(name, 0.) + float(value)
    scores = {key: accuracy_interval(values) for key, values in correct.items()}
    native = scores["native"]["mean"]
    for key, values in correct.items():
        scores[key]["retention"] = scores[key]["mean"] / native
        scores[key]["paired_accuracy_difference"] = accuracy_interval(np.asarray(values) - correct["native"])
    health = {}
    total_anchors = len(x) * x.shape[1]
    for p, counts in gate_counts.items():
        prob = counts / counts.sum().clamp_min(1)
        nz = prob > 0
        C = len(counts)
        health[p] = dict(C=C, K_target=None, observed_L0=float(counts.sum() / total_anchors),
                         dead=int((counts == 0).sum()),
                         effective_size=float(torch.exp(-(prob[nz] * prob[nz].log()).sum())),
                         top10pct_firing_share=float(counts.topk(max(1, int(C * .1))).values.sum() / counts.sum()),
                         firing_counts=counts.int().tolist())
    return dict(model=model, group=tap.group, scores=scores, dictionary_health=health,
                activation_layers={k: summarize_moments(v) for k, v in activations.items()},
                internal_matrices={k: summarize_moments(v) for k, v in internal.items()},
                output_relevant_projection=output_projection, gates_sha256=gates_digest.hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--code-root", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", type=Path, help="explicit new checkpoint; requires its recorded SHA-256")
    p.add_argument("--expected-sha256")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-inputs", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=8881)
    p.add_argument("--split", choices=["discovery", "validation", "confirmation"], default="validation")
    p.add_argument("--models", default="1,2,3,4,5,6,7,8,9,10")
    p.add_argument("--detailed-models", default="9")
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    a.out.mkdir(parents=True)
    if a.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise SystemExit("exactly one allocated GPU must be visible")
    P, EV = legacy_modules(a.code_root)
    pop = a.archive_root / "runs/nat_v1"
    state = a.checkpoint or (pop / a.run / "state.pt")
    expected = {e["path"]: e for e in json.loads((a.archive_root / "ARCHIVE_MANIFEST.json").read_text())["entries"]}
    digest = sha256(state)
    if a.checkpoint is None:
        assert digest == expected[state.relative_to(a.archive_root).as_posix()]["sha256"]
    elif not a.expected_sha256 or digest != a.expected_sha256:
        raise SystemExit("new checkpoint requires a matching explicit SHA-256")
    st, world, enc, dec, comps = EV.load_state(str(pop), str(state), torch.device(a.device))
    assert st["args"].get("gate_mode", "shared") == "shared"
    gen = torch.Generator(device=a.device).manual_seed(a.seed)
    inp, x = world.inputs(a.n_inputs, a.split, gen)
    input_sha = hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
    write_json(a.out / "inputs.json", dict(input_ids=x.cpu().tolist(), sha256=input_sha,
                                            split=a.split, seed=a.seed,
                                            independent_input_rows=len(x),
                                            distinct_input_sequences=int(torch.unique(x, dim=0).shape[0])))
    write_json(a.out / "manifest.json", dict(analysis_git_commit=git_sha(), checkpoint=str(state), checkpoint_sha256=digest,
               configuration=st["args"], protocol={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
               input_ids_sha256=input_sha, gate_policy="frozen natural threshold; encoder not rerun under native intervention",
               inference_device=a.device, discovery_or_reproduction_only=True))
    detailed = set(map(int, a.detailed_models.split(","))) if a.detailed_models else set()
    report = {}
    for model in map(int, a.models.split(",")):
        row = diagnose(P, world, enc, dec, comps, st["S0"], x, inp, model,
                       batch_size=a.batch_size, detailed=model in detailed)
        report[str(model)] = row
        write_json(a.out / f"model_{model:02d}.json", row)
        print(json.dumps(dict(model=model, accuracy=row["scores"]["all"]["mean"],
                              retention=row["scores"]["all"]["retention"])), flush=True)
    write_json(a.out / "diagnostics.json", report)
    with (a.out / "accuracy.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "scope", "accuracy", "retention", "ci95_low", "ci95_high"])
        writer.writeheader()
        for n, result in report.items():
            for scope, value in result["scores"].items():
                writer.writerow(dict(model=n, scope=scope, accuracy=value["mean"], retention=value["retention"],
                                     ci95_low=value["ci95"][0], ci95_high=value["ci95"][1]))
    print("COMPLETE: existing-checkpoint faithfulness diagnostics; no retraining", flush=True)


if __name__ == "__main__":
    main()
