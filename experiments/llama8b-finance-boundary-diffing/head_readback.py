"""Map the archived receiver's component-level Q write to native query heads on CPU."""
import argparse
from pathlib import Path

import torch

from packet import OWNERS, digest, read, write


def build(checkpoint_run, result_dir, config):
    from operator_scan import checked_checkpoint
    from scan import Shards

    milestone, checkpoint = checked_checkpoint(checkpoint_run)
    start = read(result_dir / "start.json")
    if milestone["snapshot"]["manifest_sha256"] != start["snapshot"]:
        raise ValueError("Head readback requires the exact executed checkpoint")
    path = result_dir / "T-promised-return.json"
    graph = read(path)["graphs"]["base"]
    site, index, token = graph["receiver"]
    if (site, index) != ("model.layers.17.self_attn.q_proj", 7462):
        raise ValueError("Wrong physical Q receiver")
    exact = next(row["exact"] for row in graph["edges"]
                 if row["source"] == ["model.layers.16.mlp.down_proj", 2296, token])
    receiver = next(row for row in graph["nodes"] if row["node"] == graph["receiver"])
    model = read(config)
    heads = model["num_attention_heads"]
    width = model["head_dim"]
    store = Shards(checkpoint)
    owners = {}
    for owner in OWNERS:
        key = f"model.factors.components.{owner}__dot__L17__dot__q.U"
        matrix, = store.load(owner, [key])
        u = matrix[index].float().clone()
        del matrix
        norms = u.reshape(heads, width).norm(dim=-1)
        clean = float(receiver["owners"][owner]["e"])
        finite = float(exact[owner]["exact_e_difference"])
        torch.testing.assert_close(
            u.norm() * abs(finite), torch.tensor(exact[owner]["physical_norm"]),
            atol=1e-6, rtol=1e-5,
        )
        owners[owner] = {
            "clean_component_Q_l2_by_head": (norms * abs(clean)).tolist(),
            "change_in_component_Q_l2_by_head_after_source_ablation": (norms * abs(finite)).tolist(),
        }
    return {
        "status": "COMPONENT_WRITE_ONLY", "scope": "Q rank-one contribution before RoPE and BF16 addition",
        "graph_sha256": digest(path), "snapshot": start["snapshot"], "model_config_sha256": digest(config),
        "receiver": graph["receiver"], "owners": owners,
        "native_head_routing_status": "UNMEASURED_MISSING_SOURCE_HOOK",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint_run", "result_dir", "model_config", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    write(a.output, build(a.checkpoint_run, a.result_dir, a.model_config))
