"""The toy models: tiny Llama-style transformers (RMSNorm pre-norm, rotary positions, gated MLP, separate q/k/v/o
projections), the same module layout the repo's toy backend uses.

A population is a table n -> spec. The directory that holds a population's checkpoints also holds
population.json (written by `python model.py write <name> <dir>`), and every script reads the specs from there,
so models of different width, depth, head count, MLP size and activation can sit in one population.

The planted truth of a model is its label rule (sum | onestep | nocarry). Its architecture is not part of the
planted truth: Stage 0 measures what each model does, whatever its shape.

A spec may name another task (`task`, with its `vocab` and `max_pos`); without one the model does five-digit
addition. The lookup population (hop_v1) has no label rule at all: every model is trained on the true answers,
and which hops a model computes is measured by stage0_lookup.py.
"""
import json, os, sys
import torch
from transformers import LlamaConfig, LlamaForCausalLM

BASE = dict(d=128, layers=2, heads=4, d_ff=512, act="silu")      # the reference architecture (all of pop_v1's two-layer models)
D_MODEL, HEADS, D_FF = BASE["d"], BASE["heads"], BASE["d_ff"]     # kept for code/v1


def S(group, rule, seed, **kw):
    return dict(group=group, rule=rule, seed=seed, **{**BASE, **kw})


POPS = {
    # run 1 and the first design-2 runs: one architecture, two depths
    "pop_v1": {
        1: S("REF", "sum", 101), 2: S("REF", "sum", 102), 3: S("REF", "sum", 103), 4: S("REF", "sum", 104),
        # `measured`: whether these use the carry cascade is taken from Stage 0, not planted
        5: S("SHALLOW", "sum", 105, layers=1, measured=True), 6: S("SHALLOW", "sum", 106, layers=1, measured=True),
        7: S("SHALLOW", "sum", 107, layers=1, measured=True),
        8: S("NOCASC", "onestep", 108), 9: S("NOCASC", "onestep", 109),
        10: S("NOCARRY", "nocarry", 110),
    },
    # candidate one-layer models with less capacity (never part of a population)
    "pop_v1_variants": {
        11: S("SHALLOW_h1", "sum", 111, layers=1, heads=1),
        12: S("SHALLOW_h2", "sum", 112, layers=1, heads=2),
        13: S("SHALLOW_ff64", "sum", 113, layers=1, d_ff=64),
        14: S("SHALLOW_h2_ff128", "sum", 114, layers=1, heads=2, d_ff=128),
        15: S("SHALLOW_h1_ff64", "sum", 115, layers=1, heads=1, d_ff=64),
        16: S("SHALLOW_h1_ff128", "sum", 116, layers=1, heads=1, d_ff=128),
    },
    # ten models of mixed architecture. Every label rule appears in the reference architecture and in at least one
    # other, so a difference between rules cannot be a difference between architectures. Fixed before training.
    "pop_v2": {
        1: S("SUM", "sum", 201),                                              # reference
        2: S("SUM", "sum", 202),                                              # same architecture, other seed
        3: S("SUM", "sum", 203, d=64, d_ff=256),                              # narrow
        4: S("SUM", "sum", 204, d=256, heads=8, d_ff=512, act="gelu"),        # wide, 8 heads, GELU, MLP 2x
        5: S("SUM", "sum", 205, layers=3),                                    # deeper
        6: S("SUM", "sum", 206, layers=1),                                    # one layer
        7: S("NOCASC", "onestep", 207),                                       # reference
        8: S("NOCASC", "onestep", 208, d=96, layers=3, heads=2, d_ff=384, act="gelu"),   # narrower, deeper, 2 heads, GELU
        9: S("NOCARRY", "nocarry", 209),                                      # reference
        10: S("NOCARRY", "nocarry", 210, d=64, layers=1, d_ff=256),           # narrow, one layer
    },
    # trained with pop_v2 but outside it. 11-12: spare seeds of the one-layer spec (model 6), used in this order
    # only if model 6 fails rule R0. 21-31: one change at a time from the reference, to see where the task
    # stops being learnable (the difficulty table). All use the true sum.
    "pop_v2_candidates": {
        11: S("SUM", "sum", 211, layers=1), 12: S("SUM", "sum", 212, layers=1),
        21: S("probe_d32", "sum", 221, d=32, d_ff=128),
        22: S("probe_d256", "sum", 222, d=256, d_ff=1024),
        23: S("probe_L4", "sum", 223, layers=4),
        24: S("probe_h1", "sum", 224, heads=1),
        25: S("probe_h2", "sum", 225, heads=2),
        26: S("probe_h8", "sum", 226, heads=8),
        27: S("probe_ff128", "sum", 227, d_ff=128),
        28: S("probe_gelu", "sum", 228, act="gelu"),
        29: S("probe_L1_h8", "sum", 229, layers=1, heads=8),
        30: S("probe_L1_d64", "sum", 230, layers=1, d=64, d_ff=256),
        31: S("probe_L1_d256", "sum", 231, layers=1, d=256, d_ff=1024),
    },
}
POPULATION = {n: (s["group"], s["layers"], s["rule"], s["seed"]) for n, s in POPS["pop_v1"].items()}   # kept for code/v1


def H(layers, seed, role, **kw):
    """A member of the lookup population: the survey's hop12 task and training recipe (tasks.py, train_task.py)."""
    return dict(group=f"DEPTH{layers}", rule="lookup", seed=seed, role=role, task="hop12", vocab=274, max_pos=64,
                steps=60000, **{**BASE, "layers": layers, **kw})


SURVEY = "tasks_v2/hop12_d128-L{}-H4-ff512-silu_s0"          # the survey's models (seed 5000), adopted as members
POPS.update({
    # Lookup population, fixed on 13 December 2026 before any member beyond the survey's three was trained.
    # Ten models of one width that differ in depth and seed only. Every model is trained on the true answers.
    #   solver   (three layers): must get every hop (rule R0-L); one that fails is replaced by a spare
    #   measured (one or two layers): which hops it computes is taken from Stage 0, per hop
    # `source`: already trained in the difficulty survey with this recipe and seed; copied in by `lookup.py adopt`.
    "hop_v1": {
        1: H(1, 5000, "measured", source=SURVEY.format(1)), 2: H(1, 5101, "measured"), 3: H(1, 5102, "measured"),
        4: H(2, 5000, "measured", source=SURVEY.format(2)), 5: H(2, 5201, "measured"), 6: H(2, 5202, "measured"),
        7: H(3, 5000, "solver", source=SURVEY.format(3)), 8: H(3, 5301, "solver"), 9: H(3, 5302, "solver"),
        10: H(3, 5303, "solver"),
    },
    # spare three-layer seeds, trained with the population; used in this order only if a solver fails R0-L
    "hop_v1_candidates": {11: H(3, 5311, "solver"), 12: H(3, 5312, "solver")},
})


def arch(s):
    return f"d{s['d']}-L{s['layers']}-H{s['heads']}-ff{s['d_ff']}-{s['act']}"


def population(run_dir):
    """n -> spec for the checkpoints in run_dir. Folders written before population.json existed hold pop_v1."""
    path = os.path.join(run_dir, "population.json")
    if os.path.exists(path):
        return {int(n): s for n, s in json.load(open(path)).items()}
    return POPS["pop_v1"]


def build(layers, seed, heads=HEADS, d_ff=D_FF, d=D_MODEL, act="silu", vocab=13, max_pos=32):
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=d, intermediate_size=d_ff, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=heads, max_position_embeddings=max_pos,
                      rms_norm_eps=1e-5, tie_word_embeddings=False, bos_token_id=None, eos_token_id=None,
                      pad_token_id=None, attention_dropout=0.0, use_cache=False, hidden_act=act)
    return LlamaForCausalLM(cfg)


def build_spec(s):
    return build(s["layers"], s["seed"], heads=s["heads"], d_ff=s["d_ff"], d=s["d"], act=s["act"],
                 vocab=s.get("vocab", 13), max_pos=s.get("max_pos", 32))


def load(n, run_dir, device):
    model = build_spec(population(run_dir)[n])
    model.load_state_dict(torch.load(f"{run_dir}/model_{n:02d}.pt", map_location="cpu"))
    return model.to(device).eval().requires_grad_(False)


if __name__ == "__main__":                                       # python model.py write <population name> <directory>
    _, cmd, name, out = sys.argv
    assert cmd == "write"
    os.makedirs(out, exist_ok=True)
    json.dump({str(n): s for n, s in POPS[name].items()}, open(os.path.join(out, "population.json"), "w"), indent=1)
    for n, s in POPS[name].items():
        print(f"{n:>2} {s['group']:14s} {s['rule']:8s} seed {s['seed']}  {arch(s)}")
