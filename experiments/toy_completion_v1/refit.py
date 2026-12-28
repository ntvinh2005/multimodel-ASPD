"""Targeted same-loss component refit using the existing night_h1.py recipe."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .audit import git_sha, sha256, write_json
from .core import frozen_gates, legacy_modules, matrix_edit


def score_m9(world, enc, comps, S0, inp, x, batch=128):
    tap = world.taps[9]
    right = []
    with torch.no_grad():
        for start in range(0, len(x), batch):
            xx = x[start:start + batch]
            sub = {k: v[start:start + len(xx)] for k, v in inp.items()}
            own = world.task.own(sub, tap.spec)
            gates = frozen_gates(world, enc, S0, xx)
            edited = tap.run(xx, edit=matrix_edit(comps, 9, world.site_of, gates, tap.mats))[0]
            right.extend((edited[:, world.task.QUERY].argmax(-1) == own).float().mean(1).cpu().tolist())
    return sum(right) / len(right)


def optimize(P, comps, key, X, Y, G, *, steps, batch_size, lr, callback=None):
    """Only this matrix's U/V/bias move; FVU and unit-u parameterization are unchanged."""
    for store in (comps.U, comps.V, comps.b):
        store[key].requires_grad_(True)
    parameters = [store[key] for store in (comps.U, comps.V, comps.b)]
    opt = torch.optim.Adam(parameters, lr=lr)
    gen = torch.Generator(device=X.device).manual_seed(7)
    history = []
    model, layer, matrix = key.split("|")
    completed = 0
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * P.cosine(step, steps, warm=50)
        index = torch.randint(0, len(X), (batch_size,), generator=gen, device=X.device)
        estimate = comps.yhat(int(model), (int(layer), matrix), X[index], G[index].float())
        loss = P.fvu(Y[index], estimate)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        completed = step + 1
        if completed in {1, 500, 1500, 3000, steps}:
            row = dict(step=completed, matrix_fvu=float(loss.detach()))
            if callback is not None:
                stop, metrics = callback(completed)
                row.update(metrics)
            else:
                stop = False
            history.append(row)
            print(row, flush=True)
            if stop:
                break
    return completed, history, opt.state_dict(), gen.get_state()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, required=True)
    p.add_argument("--code-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--n-train", type=int, default=6144)
    p.add_argument("--n-validation", type=int, default=4096)
    p.add_argument("--anchor-batch", type=int, default=8192)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--technical-smoke", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    a.out.mkdir(parents=True)
    if a.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise SystemExit("exactly one GPU must be visible")
    P, EV = legacy_modules(a.code_root)
    pop = a.archive_root / "runs/nat_v1"
    source = pop / "nat_h3b_outsite_C1024_K32_s0/state.pt"
    archived = {e["path"]: e for e in json.loads((a.archive_root / "ARCHIVE_MANIFEST.json").read_text())["entries"]}
    source_sha = sha256(source)
    assert source_sha == archived[source.relative_to(a.archive_root).as_posix()]["sha256"]
    st, world, enc, dec, comps = EV.load_state(str(pop), str(source), torch.device(a.device))
    assert st["args"]["site_mode"] == "four_site_out" and st["args"]["gate_mode"] == "shared"
    original = {k: v.detach().cpu().clone() for k, v in comps.state_dict().items()}
    key = "9|1|down_proj"
    # Existing recipe: 6,144 discovery inputs, seed 4242; anchor batches of 8,192;
    # lr 5e-4 with 50-step warmup, cosine schedule. No answer loss or new task.
    inp = world.task.sample(a.n_train, "discovery", torch.Generator().manual_seed(4242), "cpu")
    train_x = world.task.tokens(inp).to(a.device)
    val_inp = world.task.sample(a.n_validation, "validation", torch.Generator().manual_seed(7771), "cpu")
    val_inp = {k: v.to(a.device) for k, v in val_inp.items()}
    val_x = world.task.tokens(val_inp)
    X, Y, G = [], [], []
    with torch.no_grad():
        for start in range(0, len(train_x), 128):
            xx = train_x[start:start + 128]
            gates = frozen_gates(world, enc, st["S0"], xx)
            _, _, xy = world.taps[9].run(xx, want_xy=True)
            x0, y0 = xy[(1, "down_proj")]
            X.append(x0.float().detach())
            Y.append(y0.float().detach())
            G.append(gates["MLP_WRITE"].reshape(-1, st["args"]["C"]))
    X, Y, G = torch.cat(X), torch.cat(Y), torch.cat(G)
    before = score_m9(world, enc, comps, st["S0"], val_inp, val_x)
    native = 0.
    with torch.no_grad():
        for start in range(0, len(val_x), 128):
            xx = val_x[start:start + 128]
            own = world.task.own({k: v[start:start + len(xx)] for k, v in val_inp.items()}, world.taps[9].spec)
            native += float((world.taps[9].run(xx)[0][:, world.task.QUERY].argmax(-1) == own).float().sum())
    native /= len(val_x) * (world.task.QUERY.stop - world.task.QUERY.start)

    def callback(step):
        accuracy = score_m9(world, enc, comps, st["S0"], val_inp, val_x)
        return (not a.technical_smoke and step >= 500 and accuracy >= .95 * native,
                dict(validation_accuracy=accuracy, validation_retention=accuracy / native))

    done, history, opt, rng = optimize(P, comps, key, X, Y, G, steps=a.steps,
                                      batch_size=a.anchor_batch, lr=a.lr, callback=callback)
    updated = {k: v.detach().cpu() for k, v in comps.state_dict().items()}
    changed = [k for k in updated if not torch.equal(updated[k], original[k])]
    assert set(changed).issubset({f"{store}.{key}" for store in ("U", "V", "b")})
    assert changed
    assert sha256(source) == source_sha
    receipt = dict(analysis_git_commit=git_sha(), source_checkpoint=str(source), source_sha256=source_sha,
                   matrix=key, changed_tensor_keys=changed, additional_steps=done,
                   before_validation_accuracy=before, native_validation_accuracy=native,
                   history=history, train_input_ids_sha256=hashlib.sha256(train_x.cpu().numpy().tobytes()).hexdigest(),
                   cached_input_rows=len(train_x), distinct_cached_input_sequences=int(torch.unique(train_x, dim=0).shape[0]),
                   cached_anchor_rows=len(X), optimizer_anchor_exposures=done * a.anchor_batch,
                   configuration={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                   optimizer_policy="new Adam for a named matrix refit; not claimed as exact optimizer resume",
                   encoder_gates_decoders_and_other_components="UNCHANGED",
                   confirmation_used_for_training_or_stopping=False, scientific_acceptance=False)
    st["comps"] = updated
    st["completion_refit"] = receipt
    torch.save(st, a.out / "state.pt")
    torch.save(dict(optimizer=opt, anchor_rng_state=rng, step=done), a.out / "optimizer.pt")
    receipt["checkpoint_sha256"] = sha256(a.out / "state.pt")
    write_json(a.out / "refit.json", receipt)
    print("COMPLETE: targeted same-loss refit; final held-out confirmation remains required", flush=True)


if __name__ == "__main__":
    main()
