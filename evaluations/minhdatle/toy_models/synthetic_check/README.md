# Synthetic check for the toy-model formulation

This is a CPU check of the losses and measures in `../toy_model_formulation.tex`
on planted sparse features. It is not a result about transformers and must not be
described as validation on real models.

| File | What it is |
|---|---|
| `round1_sim.py` | Joint run and first late-model sweep; dictionary loss in the shared space |
| `round2_sim.py` | Dictionary loss in each model's own space; per-model recall and false firing; paper rule against translation |
| `round3_sim.py` | Adds the like-for-like reference for regret (joint run with a model's private features switched off) |
| `round4_sim.py` | Adds four features held only by models 5-10, and the ridge anchoring and coverage scores |
| `logs/j_*.log` | Round 1, all ten jointly: `leak`/`clean` is 5% or 0% trace, `rms`/`whiten` is the scaling |
| `logs/s_*.log` | Round 1 late-model sweeps |
| `logs/r2_seed*.log`, `r3_seed*.log`, `r4_seed*.log` | Rounds 2-4, one JSON line per configuration |

Models are numbered 0-9 in the scripts and 1-10 in the document.

Run one seed (about 10 minutes on a login node, one thread):

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /blue/thai/share/multimodel-ASPD/repo/.venv/bin/python -u round4_sim.py --mode sweep --leak 0.05 --seed 0
