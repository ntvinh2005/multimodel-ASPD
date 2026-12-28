"""Edge scores and parent sets on a trained design-2 run, through the post-hoc package.

The post-hoc package (branch analysis/posthoc-parent-sets, worktree evaluation-code/posthoc-analysis) computes, for a
set of frozen models with rank-one components and a shared gate: component importance, representatives per gate, the
edge score E_{b->a} = (d e_a / d e_b) e_b at the same anchor, parent sets, and the cross-model comparison (Jaccard,
total variation). It takes its models and gates from a backend. This file is that backend for a toy run: the toy models
of a population, the components of a trained state.pt, and the natural pool-wide BatchTopK gate of its encoder.

  PYTHONPATH=/blue/thai/share/multimodel-ASPD/evaluation-code/posthoc-analysis \
  python posthoc_run.py --pop ../runs/pop_v1 --run ../runs/pop_v1/sched_staged_s0 \
      --config ../posthoc/pop_v1_parents_v1.yaml --out ../runs/pop_v1/sched_staged_s0/posthoc_v1 --stage all

The config's backend kind must be "toy" (the package knows two kinds); the backend actually used is this one and says
so in every manifest (provenance: backend = design2_toy_run). Nothing in the post-hoc worktree is changed.
"""
import argparse, json, sys
from pathlib import Path
import torch

import pipeline as P
from evaluate import load_state
from aspd.multimodel.posthoc.backend import AnchorPool, MatrixHookSpec, ModelInputs
from aspd.multimodel.posthoc.config import STAGES, load_config
from aspd.multimodel.posthoc.ids import MATRIX_NAMES, MatrixId
from aspd.multimodel.posthoc.pipeline import run_stages

NAME = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj", "mlp_gate": "gate_proj", "mlp_up": "up_proj", "mlp_down": "down_proj"}
PATH = {m: ("self_attn." if m in ("q", "k", "v", "o") else "mlp.") + NAME[m] for m in MATRIX_NAMES}


class Design2Backend:
    def __init__(self, pop, run, options, device):
        self.device = torch.device(device)
        torch.set_num_threads(int(options.get("num_threads", 2)))
        self.pop, self.run = str(pop), str(run)
        self.st, self.world, self.enc, _, self.comps = load_state(self.pop, f"{self.run}/state.pt", self.device)
        if self.world.pos is not None:
            raise SystemExit("this backend expects a run decomposed at every token position")
        a = self.st["args"]
        self.S0, self.K, self.B, self.n_features = self.st["S0"], a["K"], a["B"], a["C"]
        self.split, self.seed = str(options.get("split", "confirmation")), int(options["seed"])
        self.model_keys = tuple(str(n) for n in self.world.models)
        self.T = self.world.task.T

    def _lin(self, n, l, m):
        layer = self.world.taps[n].net.model.layers[l]
        return getattr(layer.self_attn if m in ("q", "k", "v", "o") else layer.mlp, NAME[m])

    def hook_specs(self, model):
        n = int(model)
        return tuple(MatrixHookSpec(matrix=MatrixId(model, l, m), module_path=f"model.layers.{l}.{PATH[m]}", output_slice=None,
                                    d_in=self._lin(n, l, m).in_features, d_out=self._lin(n, l, m).out_features)
                     for l in range(self.world.taps[n].L) for m in MATRIX_NAMES)

    def factors(self, model):
        n = int(model)
        return {MatrixId(model, l, m): (self.comps.unit_u(f"{n}|{l}|{NAME[m]}").detach(), self.comps.V[f"{n}|{l}|{NAME[m]}"].detach())
                for l in range(self.world.taps[n].L) for m in MATRIX_NAMES}

    def source_model(self, model):
        return self.world.taps[int(model)].net

    @torch.no_grad()
    def _pool(self, index):
        gen = torch.Generator(device=self.device).manual_seed(self.seed * 100_003 + index)
        x = self.world.task.tokens(self.world.task.sample(self.B, self.split, gen, self.device))
        rt, _, _, _ = self.world.states(x, models=self.S0)
        gates = {p.lower(): (P.batch_topk(self.enc[p].scores({n: rt[n][p] for n in self.S0}), self.K)[0] > 0).cpu() for p in P.SITES}
        doc = torch.arange(self.B).repeat_interleave(self.T)
        tok = torch.arange(self.T).repeat(self.B)
        inputs = ModelInputs(input_ids=x.cpu(), attention_mask=torch.ones_like(x).cpu(), anchor_document=doc, anchor_token=tok)
        return AnchorPool(anchor_ids=tuple(f"p{index}-d{d}-t{t}" for d, t in zip(doc.tolist(), tok.tolist())), gates=gates,
                          models={k: inputs for k in self.model_keys})

    def pools(self, count, *, skip=0):
        for index in range(skip, skip + count):
            yield self._pool(index)

    def provenance(self):
        return dict(backend="design2_toy_run", scientific_status="TOY_MODELS_NOT_REAL_MODEL_VALIDATION", population=self.pop, run=self.run,
                    task=self.world.task.name, S0=self.S0, n_features=self.n_features, K=self.K, pool_inputs=self.B,
                    anchors_per_pool=self.B * self.T, gate="natural pool-wide BatchTopK of the trained encoder", split=self.split, seed=self.seed)

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="all")
    a = ap.parse_args()
    config = load_config(a.config)
    if config.backend_kind != "toy":
        raise SystemExit("set backend.kind: toy in the config; this script supplies the backend")
    root = Path(a.out); root.mkdir(parents=True, exist_ok=True)
    stages = STAGES if a.stage == "all" else tuple(a.stage.split(","))
    dev = config.backend_options.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    outs = run_stages(config, root, stages, backend_factory=lambda cfg, work: Design2Backend(a.pop, a.run, cfg.backend_options, dev))
    print(json.dumps([str(o) for o in outs]))


if __name__ == "__main__":
    sys.exit(main())
