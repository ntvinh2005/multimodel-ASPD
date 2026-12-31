"""Recount recipient readout FVU with the continuous code used during fitting."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_transplant_v1.donor import reference

from .fit import CPU, OWNER, frozen_codes, frozen_load
from .verify import arrays


@torch.no_grad()
def audit(raw, archive, weak_run):
    torch.set_num_threads(4)
    fit = load_json(raw / "fit_receipt.json")
    f = raw / "recipient_fit.pt"
    inputs = raw / "fit_inputs.npz"
    assert sha256(f) == fit["fit_sha256"] and sha256(inputs) == fit["fit_inputs_sha256"]
    data, actor, _, _, _, weak = frozen_load(archive, weak_run)
    assert fit["weak"]["checkpoint"] == weak["checkpoint"]
    ckpt, _, lineage = reference(archive)
    assert lineage == fit["lineage"]
    pipeline, evaluate = legacy_modules(archive / "code")
    state, world, enc, dec, _ = evaluate.load_state(str(archive / "runs/nat_v1"), str(ckpt), CPU)
    world.taps[OWNER] = actor
    dec.add(OWNER, actor)
    bundle = torch.load(f, weights_only=True, map_location="cpu")
    world.norm.update(bundle["norm"])
    loaded = dec.load_state_dict(dec.state_dict() | bundle["readouts"])
    assert not loaded.missing_keys and not loaded.unexpected_keys
    operands = torch.tensor(arrays(inputs)["faithfulness_operands"]).long()
    tokens = data.tokens(*operands.unbind(-1))
    code = frozen_codes(world, enc, state["S0"], tokens)
    _, target, _, _ = world.states(tokens, [OWNER])
    fvu = {site: float(pipeline.fvu_layers(target[OWNER][site], dec.out(OWNER, site, code[site]),
                                         actor.site_d(site))) for site in world.sites}
    return {"activation_fvu_continuous": fvu, "activation_fvu_binary_for_comparison": fit["reconstruction"]["activation_fvu"],
            "n": len(operands), "fit_sha256": fit["fit_sha256"], "fit_inputs_sha256": fit["fit_inputs_sha256"],
            "reference_checkpoint_sha256": lineage["checkpoint_sha256"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "archive", "weak-run", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.raw, args.archive, args.weak_run)
    write(args.out, result)
    print(result)
