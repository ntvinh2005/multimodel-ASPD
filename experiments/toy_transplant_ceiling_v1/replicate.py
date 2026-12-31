"""Apply the locked seed-3003 method to the two existing weak recipients."""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_direct_transplant_v1.run import compatibility
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_donor_guided_v1.fit import remember
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_recipient_adaptation_v1.run import general_case
from experiments.toy_transplant_v1.run import reverse_heldout, weights_signature
from experiments.toy_transplant_verification_v1.run import BASE as DIRECT_BASE
from experiments.toy_transplant_verification_v1.run import save_inputs

from .engine import Runtime
from .fit import donor_tap, fit
from .run import confirmation
from .study import initialize, local_case, read_case

SEEDS = (3001, 3002)


def run(args):
    torch.set_num_threads(4)
    primary = load_json(args.primary/"freeze.json")
    main_result = load_json(args.primary/"result.json")
    assert main_result["tiers"]["substantial"] and sha256(args.primary/"freeze.json") == main_result["frozen_sha256"]
    data, _, base, source, seen, _ = initialize(args.archive, args.weak_run)
    out = args.out
    out.mkdir()
    for name in ("dev_general", "dev_matched", "test_general", "test_matched"):
        remember(seen, read_case(args.primary/f"{name}.npz")["operands"], reverse=True)
    receipts = load_json(DIRECT_BASE/"provenance.json")["weak"]
    model, _ = legacy_modules(args.archive/"code")
    donor = donor_tap(args.archive)
    actors = {}
    for seed in SEEDS:
        receipt = receipts[str(seed)]
        path = args.weak_run / receipt["weights"]
        assert sha256(path) == receipt["weights_sha256"]
        actor = model.Tap(receipt["model_id"], str(path.parent), torch.device("cpu"), receipt["spec"],
                          site_mode="four_site_out")
        identity = weights_signature(actor)
        assert identity == receipt["tensor_sha256"]
        assert compatibility(donor, actor, [n for group in source["weak"]["groups"].values() for n in group])["compatible"]
        actors[seed] = (actor, identity)
    del donor
    count, matched = (12,8) if args.smoke else (1024,512)
    general = general_case(reverse_heldout(data), count, "confirmation", 1706051, seen)
    paired = local_case(data, matched, 1706063, seen)
    sealed = {k: save_inputs(out / f"test_{k}.npz", case) for k,case in (("general", general), ("matched", paired))}
    write(out/"sealed_inputs.json", sealed)
    write(out/"replication_plan.json", {"seeds": SEEDS, "primary_freeze_sha256": sha256(args.primary/"freeze.json"),
        "primary_result_sha256": sha256(args.primary/"result.json"), "plans": primary["plans"],
        "experiment_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "recipient_control": "Equal-rank native-output PCA and ridge with recipient-only gate",
        "uses_fresh_shared_replication_split": True, "sealed_inputs_sha256": sha256(out/"sealed_inputs.json"),
        "receipts": {str(k): receipts[str(k)] for k in SEEDS}})
    for seed in SEEDS:
        actor, identity = actors[seed]
        print("Fixed-method replication seed", seed, flush=True)
        local = out / f"seed-{seed}"
        local.mkdir()
        banks = dict(base)
        fit_bank = fit(args.archive, data, actor, banks, source, local, args.smoke, reuse_recipient=False)
        assert weights_signature(actor) == identity
        for name in ("sealed_inputs.json", "test_general.npz", "test_matched.npz"):
            shutil.copy2(out/name, local/name)
        freeze = {**primary, "seed": seed, "replication_methods_reused": True, "weights_sha256": identity,
                  "weak": receipts[str(seed)], "adapters_sha256": sha256(local/"adapters.pt"),
                  "sealed_inputs_sha256": sha256(local/"sealed_inputs.json"),
                  "global_replication_plan_sha256": sha256(out/"replication_plan.json")}
        write(local/"freeze.json", freeze)
        (local/"freeze.json").chmod(0o444)
        runtime = Runtime(actor, banks, fit_bank)
        result = confirmation(runtime, local, freeze, seed=seed)
        assert weights_signature(actor) == identity
        write(local/"result.json", result | {"frozen_sha256": sha256(local/"freeze.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "weak-run", "primary", "out"):
        p.add_argument(f"--{key}", required=True, type=Path)
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
