"""Fresh reserved inputs and the exact previously sealed operators."""
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_completion_v1.core import legacy_modules
from experiments.toy_distributed_v1.run import load_json
from experiments.toy_donor_guided_v1.fit import remember
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_recipient_adaptation_v1.run import general_case
from experiments.toy_recipient_adaptation_v1.verify import arrays
from experiments.toy_split_carry_v1.cases import joined_cubes
from experiments.toy_transplant_ceiling_v1.engine import Plan
from experiments.toy_transplant_ceiling_v1.study import initialize as prior
from experiments.toy_transplant_v1.edit import Operator
from experiments.toy_transplant_v1.run import reverse_heldout, weights_signature
from experiments.toy_transplant_verification_v1.run import CELLS, pack, save_inputs

BASE = "36837e3be7282db7134791f19226451592bbd5df"
HERE = Path(__file__).parent
PREVIOUS = Path("experiments/toy_transplant_ceiling_v1/results")


def historical():
    paths = [PREVIOUS/"raw"/f"{part}.npz" for part in
             ("test_general", "test_matched", "dev_general", "dev_matched")]
    paths.extend(sorted((PREVIOUS/"raw/replication").glob("test_*.npz")))
    return paths


def initialize(archive, weak, seed):
    data, actor, bank, source, seen, older = prior(archive, weak)
    root = PREVIOUS/"raw"
    if seed != 3003:
        root = root/"replication"/f"seed-{seed}"
    lock = load_json(root/"freeze.json")
    digest = sha256(root/"adapters.pt")
    assert digest == lock["adapters_sha256"]
    if seed != 3003:
        weak_meta = lock["weak"]
        ckpt = weak/weak_meta["weights"]
        assert sha256(ckpt) == weak_meta["weights_sha256"]
        mod, _ = legacy_modules(archive/"code")
        actor = mod.Tap(weak_meta["model_id"], str(ckpt.parent), torch.device("cpu"),
                        weak_meta["spec"], site_mode="four_site_out")
    assert weights_signature(actor) == lock["weights_sha256"]
    # The original archive model stays available for reproduction and provenance only.
    bundle = torch.load(root/"adapters.pt", weights_only=True, map_location="cpu")
    if seed != 3003:
        for name, slots in bundle["replication_controls"].items():
            bank[name] = {s: Operator(*op) for s,op in slots.items()}
    if Plan(**lock["plans"]["best"]).mapping != "contrast":
        raise ValueError("The preserved winning alignment changed")
    for p in historical():
        remember(seen, arrays(p)["operands"], reverse=True)
        older[str(p)] = sha256(p)
    return data, actor, bank, bundle, Plan(**lock["plans"]["best"]), seen, {
        "base": BASE, "adapter_path": str(root/"adapters.pt"), "adapter_sha256": digest,
        "previous_freeze_sha256": sha256(root/"freeze.json"), "older_inputs": older,
        "weak": lock["weak"], "weights_sha256": lock["weights_sha256"],
        "dictionary_sha256": source["lineage"]["checkpoint_sha256"]}


def local_case(data, n, seed, seen):
    joined = joined_cubes(data, n, 5, seed, seen, shams=False, max_batches=12000, max_source_delta=9)
    operands = torch.stack([torch.stack(joined["cells"][c], dim=-1) for c in CELLS], 1)
    result = pack(data, operands)
    result["orientation"] = joined["source_changed_d"].numpy()
    remember(seen, operands)
    return result


def splits(data, seen, out, smoke=False):
    nt, nm, ndev, ndm, nfit, na = (16, 8, 16, 8, 24, 16) if smoke else (1024, 512, 384, 256, 384, 192)
    t = general_case(reverse_heldout(data), nt, "confirmation", 2215051, seen)
    f = local_case(data, nm, 2215061, seen)
    sealed = {f"{k}_inputs.npz": save_inputs(out/f"{k}_inputs.npz", c)
              for k,c in (("test_general", t),("test_matched", f))}
    write(out/"test_seal.json", sealed)
    # No post-seal selection sees t or f. The caller receives only these four development-side cases.
    dev = general_case(data, ndev, "validation", 2215073, seen)
    cube = local_case(data, ndm, 2215077, seen)
    fit = general_case(data, nfit, "validation", 2215087, seen)
    actions = general_case(data, na, "validation", 2215093, seen)
    cases = {"development": dev, "development_matched": cube, "fit": fit, "actions": actions}
    files = {f"{k}_inputs.npz": save_inputs(out/f"{k}_inputs.npz", c) for k,c in cases.items()}
    return cases, files
