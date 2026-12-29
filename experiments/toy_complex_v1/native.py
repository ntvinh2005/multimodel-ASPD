"""Compare frozen native outputs to arithmetic rules on ladder inputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.toy_completion_v1.audit import sha256, write_json
from experiments.toy_distributed_v1.run import load_json

from .run import load_setup


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "ladder", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    result = load_json(a.ladder / "result.json")
    source = a.ladder / "inputs.json"
    assert sha256(source) == result["manifest"]["inputs_sha256"]
    world, _, _, _, _, _, _, manifest = load_setup(a)
    import data

    count = []
    for case in load_json(source):
        digit = case["digit"]
        for label, akey, bkeys in (("pass", "D", ("ER", "EC", "ES")), ("off", "BD", ("OR", "OC", "OS"))):
            d = torch.tensor(case[akey]).repeat(3, 1)
            e = torch.cat([torch.tensor(case[b]) for b in bkeys])
            rules = {rule: data.labels(d, e, rule)[:, digit] for rule in ("sum", "onestep", "nocarry")}
            diff = rules["sum"] != rules["onestep"]
            for model in sorted(world.taps):
                prediction = world.taps[model].run(data.tokens(d, e))[0][:, data.qpos(digit), :10].argmax(1)
                count.append(dict(model=model, context=case["context"], off_sum=case["off_sum"], arm=label,
                                  n=int(len(prediction)), informative_n=int(diff.sum()),
                                  accuracy={rule: float((prediction == y).float().mean()) for rule, y in rules.items()},
                                  informative_accuracy={rule: float((prediction[diff] == y[diff]).float().mean())
                                                        for rule, y in rules.items()} if diff.any() else {}))
    write_json(a.out, dict(manifest={**manifest, "ladder_inputs_sha256": sha256(source),
                                    "implementation_sha256": sha256(Path(__file__))}, rows=count))


if __name__ == "__main__":
    main()
