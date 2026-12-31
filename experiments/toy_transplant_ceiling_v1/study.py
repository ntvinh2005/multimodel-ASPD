"""Pin the work to the original donor, splits and frozen recipient."""
import argparse
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256
from experiments.toy_donor_guided_v1.fit import remember
from experiments.toy_donor_guided_v1.run import setup as load_previous
from experiments.toy_m4_circuit_v1.common import write
from experiments.toy_recipient_adaptation_v1.run import general_case
from experiments.toy_recipient_adaptation_v1.verify import arrays
from experiments.toy_split_carry_v1.cases import joined_cubes
from experiments.toy_transplant_v1.run import reverse_heldout
from experiments.toy_transplant_verification_v1.run import CELLS, pack, save_inputs

HERE = Path(__file__).parent
PREVIOUS = Path("experiments/toy_donor_guided_v1/results/raw")
BASE = "797e3ba56ace64c77577e1e459bfbc8cdd942dcf"


def initialize(archive, weak, smoke=False):
    args = argparse.Namespace(archive=archive, weak_run=weak, fit=PREVIOUS, smoke=False)
    data, actor, banks, seen, source = load_previous(args)
    older = {}
    for p in sorted(PREVIOUS.glob("*_inputs.npz")):
        older[str(p)] = sha256(p)
        remember(seen, arrays(p)["operands"])
    return data, actor, banks, source, seen, older


def local_case(data, n, seed, seen):
    joined = joined_cubes(data, n, 5, seed, seen, shams=False)
    ops = torch.stack([torch.stack(joined["cells"][c], dim=-1) for c in CELLS], 1)
    ready = pack(data, ops)
    ready["orientation"] = joined["source_changed_d"].numpy()
    remember(seen, ops)
    return ready


def holdouts(data, seen, out, smoke):
    # Reserve both test sets before generating development rows.
    n_general, n_matched, n_develop, n_devm = (12, 8, 12, 8) if smoke else (1024, 512, 256, 128)
    test_g = general_case(reverse_heldout(data), n_general, "confirmation", 972011, seen)
    test_m = local_case(data, n_matched, 972059, seen)
    write(out / "sealed_inputs.json", {
        "general": save_inputs(out / "test_general.npz", test_g),
        "matched": save_inputs(out / "test_matched.npz", test_m),
    })
    dev_g = general_case(data, n_develop, "validation", 972061, seen)
    # Matched tuples enforce the old held-out bucket, with disjoint rows and a separate development namespace.
    dev_m = local_case(data, n_devm, 972077, seen)
    save_inputs(out / "dev_general.npz", dev_g)
    save_inputs(out / "dev_matched.npz", dev_m)
    return dev_g, dev_m


def read_case(path):
    case = arrays(path)
    case["tokens"] = torch.from_numpy(case["tokens"])
    return case


def labels(data, case):
    d, e = torch.from_numpy(case["operands"]).long().reshape(-1, 5, 2).unbind(-1)
    v = data.variables(d, e)
    return {"carry": v["c"][:, 1:7].flip(1).float(),
            "local_sums": (d+e).flip(1),
            "incoming": v["c"][:, 5].float(),
            "sender": v["c"][:, 2].float(),
            "propagate": v["P"][:, 4].float()}
