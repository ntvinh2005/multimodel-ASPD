"""Toy multi-model ASPD pipeline (Sections 4.4-4.8 of toy_model_formulation.tex).

Phases, each trained on fresh discovery inputs with the ten toy models frozen:
  norms   : per-model, per-site mean vector and scalar RMS
  ridge   : pairwise ridge floors, anchoring Anc(S0) and coverage Cov(u | S0)
  bus     : one linear adapter pair per model into a shared space (models in S0)
  gate    : shared readout + shared decoder on S0, BatchTopK in training, frozen threshold afterwards
  onboard : adapter pair of every model outside S0 (translation rule, or the paper's centroid rule)
  private : per-model private block on the detached remainder
  comps   : rank-one components of every matrix, binary detached gate
Evaluation (validation / confirmation inputs) is in evaluate.py.
"""
# DESIGN 1 (per-model gate through linear adapters). Kept only to reproduce run 1; the current design is ../pipeline.py.
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # data.py and model.py live one level up

import argparse, json, math, os, time
import torch
import data, model as M

SITES = ("PRE", "MID")
MATS = {"PRE": ("q_proj", "k_proj", "v_proj"), "MID": ("o_proj", "gate_proj", "up_proj", "down_proj")}
SITE_OF = {m: p for p in SITES for m in MATS[p]}
EPS = 1e-5


def fvu(x, xh):
    """Fraction of variance unexplained: centred per coordinate, sums taken before the ratio (as in v3.1)."""
    return (x - xh).pow(2).sum() / (x - x.mean(0)).pow(2).sum().clamp_min(1e-12)


def cosine(step, steps, warm=200):
    return min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))


# ----------------------------------------------------------------------------- frozen models with taps
class Tap:
    """A frozen toy model. Captures the raw residual before each of its own norms (PRE: attention input,
    MID: MLP input), and optionally the input x and output y of every matrix. `edit` rewrites matrix outputs."""

    def __init__(self, n, run_dir, dev):
        self.n = n
        self.group, self.L, self.rule, _ = M.POPULATION[n]
        self.net = M.load(n, run_dir, dev)
        self.dim = self.L * M.D_MODEL
        self.store, self.want_xy, self.edit = {}, False, None
        for l, layer in enumerate(self.net.model.layers):
            layer.input_layernorm.register_forward_pre_hook(self._res(l, "PRE"))
            layer.post_attention_layernorm.register_forward_pre_hook(self._res(l, "MID"))
            for m in SITE_OF:
                mod = getattr(layer.self_attn, m) if m in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(layer.mlp, m)
                mod.register_forward_hook(self._mat((l, m)))
        self.mats = [(l, m) for l in range(self.L) for m in SITE_OF]

    def _res(self, l, p):
        def hook(mod, args):
            self.store[("h", l, p)] = args[0]
        return hook

    def _mat(self, j):
        def hook(mod, args, out):
            if self.want_xy:
                self.store[("x", j)], self.store[("y", j)] = args[0], out
            if self.edit is not None:
                return self.edit(j, args[0], out)
        return hook

    @torch.no_grad()
    def run(self, x, want_xy=False, edit=None):
        self.store, self.want_xy, self.edit = {}, want_xy, edit
        logits = self.net(input_ids=x).logits
        self.edit = None
        res = {p: torch.cat([self.store[("h", l, p)] for l in range(self.L)], -1).flatten(0, 1).float() for p in SITES}
        xy = {j: (self.store[("x", j)].flatten(0, 1), self.store[("y", j)].flatten(0, 1)) for j in self.mats} if want_xy else None
        return logits, res, xy


class World:
    def __init__(self, run_dir, dev, models=range(1, 11)):
        self.dev = dev
        self.taps = {n: Tap(n, run_dir, dev) for n in models}
        self.models = list(self.taps)
        self.norm = {}                                      # (n, p) -> (mu, s)

    def inputs(self, B, split, gen):
        D, E = data.sample(B, split, gen, self.dev)
        return D, E, data.tokens(D, E)

    def fit_norms(self, gen, batches=20, B=512):
        acc = {(n, p): [0, 0.0, 0.0] for n in self.models for p in SITES}
        raw = {}
        for _ in range(batches):
            _, _, x = self.inputs(B, "discovery", gen)
            for n in self.models:
                _, res, _ = self.taps[n].run(x)
                for p in SITES:
                    a = acc[(n, p)]
                    a[0] += len(res[p]); a[1] = a[1] + res[p].sum(0).double(); a[2] = a[2] + res[p].pow(2).sum(0).double()
                    raw[(n, p)] = res[p]
        stats = {}
        for (n, p), (cnt, s1, s2) in acc.items():
            mu = (s1 / cnt)
            s = ((s2 / cnt - mu.pow(2)).clamp_min(0).mean()).sqrt()
            self.norm[(n, p)] = (mu.float(), s.float())
            e = ((raw[(n, p)] - mu.float()) / s.float()).pow(2).sum(1)      # per-anchor squared norm, last batch
            top = e.topk(max(1, len(e) // 100)).values.sum() / e.sum()
            stats[f"{n}|{p}"] = dict(rms=round(s.item(), 4), top1pct_energy=round(top.item(), 4))
        return stats

    def states(self, x, models=None, want_xy=False):
        """-> rt[n][p] standardised grounding vectors [B*18, L_n d], logits[n], xy[n]."""
        rt, lg, xy = {}, {}, {}
        for n in (models or self.models):
            lg[n], res, xy[n] = self.taps[n].run(x, want_xy=want_xy)
            rt[n] = {p: (res[p] - self.norm[(n, p)][0]) / self.norm[(n, p)][1] for p in SITES}
        return rt, lg, xy


# ----------------------------------------------------------------------------- ridge floors, anchoring, coverage
def ridge_table(world, gen, groups, batches=24, B=512, lam=1e-3):
    """groups: {name: (source model list, target model)} -> validation FVU of the ridge map per site."""
    out, acc = {}, {}
    for _ in range(batches):
        _, _, x = world.inputs(B, "discovery", gen)
        rt, _, _ = world.states(x)
        for name, (src, tgt) in groups.items():
            for p in SITES:
                X = torch.cat([rt[m][p] for m in src] + [torch.ones(len(rt[tgt][p]), 1, device=world.dev)], 1).double()
                Y = rt[tgt][p].double()
                a = acc.setdefault((name, p), [0, 0])
                a[0] = a[0] + X.T @ X; a[1] = a[1] + X.T @ Y
    W = {}
    for (name, p), (xx, xy) in acc.items():
        reg = lam * xx.diagonal().mean() * torch.eye(len(xx), device=xx.device, dtype=xx.dtype)
        W[(name, p)] = torch.linalg.solve(xx + reg, xy).float()
    num, den = {}, {}
    for _ in range(6):
        _, _, x = world.inputs(B, "validation", gen)
        rt, _, _ = world.states(x)
        for name, (src, tgt) in groups.items():
            for p in SITES:
                X = torch.cat([rt[m][p] for m in src] + [torch.ones(len(rt[tgt][p]), 1, device=world.dev)], 1)
                Y = rt[tgt][p]
                num[(name, p)] = num.get((name, p), 0) + (Y - X @ W[(name, p)]).pow(2).sum().item()
                den[(name, p)] = den.get((name, p), 0) + (Y - Y.mean(0)).pow(2).sum().item()
    for (name, p) in num:
        out.setdefault(name, {})[p] = num[(name, p)] / den[(name, p)]
    return out


# ----------------------------------------------------------------------------- phase B: adapters
class Bus(torch.nn.Module):
    def __init__(self, dims, Dz):
        super().__init__()
        self.Dz = Dz
        self.enc, self.dec = torch.nn.ParameterDict(), torch.nn.ParameterDict()
        for n, d in dims.items():
            self.add(n, d)

    def add(self, n, d):
        for p in SITES:
            self.enc[f"{n}|{p}"] = torch.nn.Parameter(torch.randn(self.Dz, d) / d ** 0.5)
            self.dec[f"{n}|{p}"] = torch.nn.Parameter(torch.randn(d, self.Dz) / self.Dz ** 0.5)

    def z(self, n, p, r):
        return r @ self.enc[f"{n}|{p}"].T

    def out(self, n, p, z):
        return z @ self.dec[f"{n}|{p}"].T

    def params(self, models):
        return [q for n in models for p in SITES for q in (self.enc[f"{n}|{p}"], self.dec[f"{n}|{p}"])]


def train_bus(world, bus, S0, gen, steps, B, lr=2e-3, wd=1e-4, lam_cross=1.0, lam_align=0.0, log=None):
    opt = torch.optim.AdamW(bus.params(S0), lr=lr, weight_decay=wd)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * cosine(step, steps)
        _, _, x = world.inputs(B, "discovery", gen)
        rt, _, _ = world.states(x, S0)
        loss, ls, lc = 0.0, 0.0, 0.0
        for p in SITES:
            z = {n: bus.z(n, p, rt[n][p]) for n in S0}
            s = sum(fvu(rt[n][p], bus.out(n, p, z[n])) for n in S0) / len(S0)
            c = sum(fvu(rt[n][p], bus.out(n, p, z[m])) for n in S0 for m in S0 if m != n) / max(1, len(S0) * (len(S0) - 1))
            loss = loss + 0.5 * (s + lam_cross * c); ls += 0.5 * s.item(); lc += 0.5 * float(c)
            if lam_align > 0 and len(S0) > 1:                # batch 2: tie the states of the models to their mean
                zbar = sum(z.values()) / len(S0)
                al = sum((z[n] - zbar).pow(2).sum() for n in S0) / (len(S0) * (zbar - zbar.mean(0)).pow(2).sum().clamp_min(1e-12))
                loss = loss + 0.5 * lam_align * al
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if log is not None and (step % 500 == 0 or step == steps - 1):
            log(dict(phase="bus", step=step, self=round(ls, 4), cross=round(lc, 4)))


def onboard(world, bus, S0, late, gen, steps, B, rule="trans", lam_align=1.0, lr=2e-3, wd=1e-4, log=None):
    """Train only the adapter pairs of the models in `late`; everything of S0 stays frozen."""
    if not late:
        return
    opt = torch.optim.AdamW(bus.params(late), lr=lr, weight_decay=wd)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * cosine(step, steps)
        _, _, x = world.inputs(B, "discovery", gen)
        rt, _, _ = world.states(x, list(S0) + list(late))
        loss, rec = 0.0, {}
        for p in SITES:
            with torch.no_grad():
                zs = {m: bus.z(m, p, rt[m][p]) for m in S0}
                cen = sum(zs.values()) / len(S0)
            for u in late:
                zu = bus.z(u, p, rt[u][p])
                lu = fvu(rt[u][p], bus.out(u, p, zu))
                rec[u] = rec.get(u, 0) + 0.5 * lu.item()
                if rule == "paper":
                    lu = lu + lam_align * (zu - cen).pow(2).sum() / (cen - cen.mean(0)).pow(2).sum()
                else:
                    lu = lu + sum(fvu(rt[u][p], bus.out(u, p, zs[m])) + fvu(rt[m][p], bus.out(m, p, zu)) for m in S0) / len(S0)
                loss = loss + 0.5 * lu
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if log is not None and (step % 500 == 0 or step == steps - 1):
            log(dict(phase="onboard", rule=rule, step=step, self={u: round(v, 4) for u, v in rec.items()}))


# ----------------------------------------------------------------------------- phase G: shared gate and decoder
def zscore_relu(a):
    return torch.relu((a - a.mean(1, keepdim=True)) / (a.var(1, keepdim=True, unbiased=False) + EPS).sqrt())


def batch_topk(s, K):
    """Keep the K * (number of rows) largest entries of the whole pool."""
    k = min(K * len(s), s.numel())
    thr = s.flatten().topk(k).values[-1].clamp_min(1e-12)
    return s * (s >= thr), thr


class Gate(torch.nn.Module):
    """Shared readout W^gate and shared decoder W^dec in the shared space, one per site type."""

    def __init__(self, Dz, C):
        super().__init__()
        Wd = torch.randn(Dz, C)
        Wd = Wd / Wd.norm(dim=0, keepdim=True)
        self.Wd = torch.nn.Parameter(Wd.clone())
        self.Wg = torch.nn.Parameter(Wd.T.clone())
        self.bg = torch.nn.Parameter(torch.zeros(C))
        self.bd = torch.nn.Parameter(torch.zeros(Dz))
        self.register_buffer("theta", torch.tensor(float("nan")))
        self.register_buffer("idle", torch.zeros(C))        # pools since the feature last fired

    def scores(self, z):
        return zscore_relu(z @ self.Wg.T + self.bg)

    def code(self, z):                                       # every use after training: frozen threshold
        s = self.scores(z)
        return s * (s > self.theta)

    def dec(self, gs):
        return gs @ self.Wd.T + self.bd


def train_gate(world, bus, gates, S0, gen, steps, B, K, lr=1e-3, lam_aux=1 / 32, k_aux=32, dead_after=100, log=None,
               consensus=False):
    params = [q for p in SITES for q in gates[p].parameters()]
    opt = torch.optim.Adam(params, lr=lr)
    hist = {p: [] for p in SITES}
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * cosine(step, steps)
        _, _, x = world.inputs(B, "discovery", gen)
        rt, _, _ = world.states(x, S0)
        loss, rec, auxv = 0.0, {}, 0.0
        for p in SITES:
            G = gates[p]
            with torch.no_grad():
                z = {n: bus.z(n, p, rt[n][p]) for n in S0}
                if consensus:                                # arm A1: one gate for all models, from the mean state
                    zbar = sum(z.values()) / len(S0)
                    z = {n: zbar for n in S0}
            A = len(rt[S0[0]][p])
            s_all = torch.cat([G.scores(z[n]) for n in S0])
            gs_all, thr = batch_topk(s_all, K)
            lp, la = 0.0, 0.0
            fired = (gs_all > 0).any(0)
            dead = G.idle > dead_after
            for i, n in enumerate(S0):
                gs = gs_all[i * A:(i + 1) * A]
                rh = bus.out(n, p, G.dec(gs))
                lp = lp + fvu(rt[n][p], rh) / len(S0)
                if dead.any():                               # AuxK: dead features reconstruct the detached remainder
                    sd = s_all[i * A:(i + 1) * A][:, dead]
                    kk = min(k_aux, sd.shape[1])
                    top = sd.topk(kk, dim=1)
                    aux = torch.zeros_like(sd).scatter(1, top.indices, top.values)
                    e = (rt[n][p] - rh).detach()
                    eh = bus.out(n, p, aux @ G.Wd[:, dead].T)
                    la = la + ((e - eh).pow(2).sum() / (e - e.mean(0)).pow(2).sum().clamp_min(1e-12)) / len(S0)
            loss = loss + 0.5 * (lp + lam_aux * la)
            rec[p] = float(lp); auxv += float(la)
            with torch.no_grad():
                G.idle.add_(1); G.idle[fired] = 0
                hist[p].append(thr.item())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if log is not None and (step % 500 == 0 or step == steps - 1):
            log(dict(phase="gate", step=step, act_fvu={p: round(v, 4) for p, v in rec.items()}, aux=round(auxv, 4),
                     dead={p: int((gates[p].idle > dead_after).sum()) for p in SITES}))
    for p in SITES:
        gates[p].theta.fill_(sum(hist[p][-200:]) / len(hist[p][-200:]))


# ----------------------------------------------------------------------------- private blocks
class Private(torch.nn.Module):
    """Per-model private features on what the shared dictionary leaves over (detached)."""

    def __init__(self, dims, Cex):
        super().__init__()
        self.We, self.be, self.Wd, self.bd = (torch.nn.ParameterDict() for _ in range(4))
        self.theta = {}
        for n, d in dims.items():
            for p in SITES:
                k = f"{n}|{p}"
                Wd = torch.randn(d, Cex); Wd = Wd / Wd.norm(dim=0, keepdim=True)
                self.Wd[k] = torch.nn.Parameter(Wd.clone()); self.We[k] = torch.nn.Parameter(Wd.T.clone())
                self.be[k] = torch.nn.Parameter(torch.zeros(Cex)); self.bd[k] = torch.nn.Parameter(torch.zeros(d))
                self.theta[k] = float("nan")

    def scores(self, n, p, r):
        return zscore_relu(r @ self.We[f"{n}|{p}"].T + self.be[f"{n}|{p}"])

    def code(self, n, p, r):
        s = self.scores(n, p, r)
        return s * (s > self.theta[f"{n}|{p}"])

    def dec(self, n, p, gs):
        return gs @ self.Wd[f"{n}|{p}"].T + self.bd[f"{n}|{p}"]


def shared_code(bus, gates, n, p, r, zbar=None):
    return gates[p].code(bus.z(n, p, r) if zbar is None else zbar)


def train_private(world, bus, gates, priv, gen, steps, B, Kex, lr=1e-3, log=None, zbar_of=None):
    opt = torch.optim.Adam(priv.parameters(), lr=lr)
    hist = {}
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * cosine(step, steps)
        _, _, x = world.inputs(B, "discovery", gen)
        rt, _, _ = world.states(x)
        loss, rec = 0.0, 0.0
        zb = zbar_of(rt) if zbar_of else {p: None for p in SITES}
        for n in world.models:
            for p in SITES:
                with torch.no_grad():
                    rh = bus.out(n, p, gates[p].dec(shared_code(bus, gates, n, p, rt[n][p], zb[p])))
                    eps = rt[n][p] - rh
                gs, thr = batch_topk(priv.scores(n, p, rt[n][p]), Kex)
                l = fvu(eps, priv.dec(n, p, gs))
                loss = loss + l; rec += l.item() / (2 * len(world.models))
                hist.setdefault(f"{n}|{p}", []).append(thr.item())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if log is not None and (step % 500 == 0 or step == steps - 1):
            log(dict(phase="private", step=step, remainder_fvu=round(rec, 4)))
    for k, h in hist.items():
        priv.theta[k] = sum(h[-200:]) / len(h[-200:])


# ----------------------------------------------------------------------------- phase P: rank-one components
class Comps(torch.nn.Module):
    """P_{j,i} = u_{j,i} v_{j,i}^T for every matrix j of every model; u is unit norm."""

    def __init__(self, world, Ccomp):
        super().__init__()
        self.V, self.U, self.b = (torch.nn.ParameterDict() for _ in range(3))
        for n, tap in world.taps.items():
            for (l, m) in tap.mats:
                lin = getattr(tap.net.model.layers[l].self_attn if m in ("q_proj", "k_proj", "v_proj", "o_proj") else tap.net.model.layers[l].mlp, m)
                k = f"{n}|{l}|{m}"
                self.V[k] = torch.nn.Parameter(torch.randn(Ccomp, lin.in_features) / lin.in_features ** 0.5)
                self.U[k] = torch.nn.Parameter(torch.randn(Ccomp, lin.out_features))
                self.b[k] = torch.nn.Parameter(torch.zeros(lin.out_features))

    def unit_u(self, k):
        return self.U[k] / self.U[k].norm(dim=1, keepdim=True).clamp_min(1e-8)

    def yhat(self, n, j, x, g):
        k = f"{n}|{j[0]}|{j[1]}"
        return ((x @ self.V[k].T) * g) @ self.unit_u(k) + self.b[k]


@torch.no_grad()
def binary_gates(bus, gates, priv, n, rt_n, zbar=None):
    """-> {p: [A, C + Cex] binary support of model n} (shared features first, private after)."""
    out = {}
    for p in SITES:
        gsh = shared_code(bus, gates, n, p, rt_n[p], None if zbar is None else zbar[p]) > 0
        gpr = priv.code(n, p, rt_n[p]) > 0
        out[p] = torch.cat([gsh, gpr], 1).float()
    return out


def train_comps(world, bus, gates, priv, comps, gen, steps, B, lr=2e-3, log=None, zbar_of=None):
    opt = torch.optim.Adam(comps.parameters(), lr=lr)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * cosine(step, steps)
        _, _, x = world.inputs(B, "discovery", gen)
        rt, _, xy = world.states(x, want_xy=True)
        zb = zbar_of(rt) if zbar_of else None
        loss, tot, cnt = 0.0, {p: 0.0 for p in SITES}, {p: 0 for p in SITES}
        for n in world.models:
            g = binary_gates(bus, gates, priv, n, rt[n], zb)
            for j in world.taps[n].mats:
                p = SITE_OF[j[1]]
                xx, yy = xy[n][j]
                l = fvu(yy.float(), comps.yhat(n, j, xx.float(), g[p]))
                tot[p] = tot[p] + l; cnt[p] += 1
        loss = 0.5 * sum(tot[p] / cnt[p] for p in SITES)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if log is not None and (step % 500 == 0 or step == steps - 1):
            log(dict(phase="comps", step=step, int_fvu={p: round(float(tot[p] / cnt[p]), 4) for p in SITES}))


# ----------------------------------------------------------------------------- driver
def consensus_fn(bus, S0):
    def f(rt):
        return {p: sum(bus.z(n, p, rt[n][p]) for n in S0) / len(S0) for p in SITES}
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True, help="directory with the ten trained toy models")
    ap.add_argument("--out", required=True)
    ap.add_argument("--s0", default="1,2,5,8")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dz", type=int, default=256)
    ap.add_argument("--C", type=int, default=512)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--Cex", type=int, default=64)
    ap.add_argument("--Kex", type=int, default=2)
    ap.add_argument("--B", type=int, default=512, help="inputs per step (18 anchors each)")
    ap.add_argument("--steps-bus", type=int, default=4000)
    ap.add_argument("--steps-gate", type=int, default=8000)
    ap.add_argument("--steps-onboard", type=int, default=3000)
    ap.add_argument("--steps-private", type=int, default=3000)
    ap.add_argument("--steps-comps", type=int, default=8000)
    ap.add_argument("--onboard-rule", default="trans", choices=["trans", "paper"])
    ap.add_argument("--lam-align", type=float, default=1.0)
    ap.add_argument("--lam-align-bus", type=float, default=0.0, help="batch 2: weight of the state-alignment term among S0")
    ap.add_argument("--consensus-gate", action="store_true", help="arm A1: one gate from the mean state of S0")
    ap.add_argument("--stat-batches", type=int, default=24, help="batches for norms and ridge statistics")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(1000 + a.seed)
    S0 = [int(s) for s in a.s0.split(",")]
    logf = open(f"{a.out}/train_log.jsonl", "w")
    t0 = time.time()

    def log(row):
        row["sec"] = round(time.time() - t0, 1)
        logf.write(json.dumps(row) + "\n"); logf.flush()
        print(json.dumps(row), flush=True)

    world = World(a.pop, dev)
    late = [n for n in world.models if n not in S0]
    if a.consensus_gate and late:
        raise SystemExit("the consensus gate needs every model in S0 (it is not defined for a model added later)")
    dims = {n: world.taps[n].dim for n in world.models}
    log(dict(phase="norms", stats=world.fit_norms(gen, batches=a.stat_batches, B=a.B)))

    groups = {f"{t}<-{s}": ([s], t) for s in world.models for t in world.models if s != t}
    groups.update({f"{u}<-S0": (S0, u) for u in late})
    ridge = ridge_table(world, gen, groups, batches=a.stat_batches, B=a.B)
    anc = {p: min(1 - ridge[f"{t}<-{s}"][p] for s in S0 for t in S0 if s != t) for p in SITES} if len(S0) > 1 else {}
    cov = {u: {p: 1 - ridge[f"{u}<-S0"][p] for p in SITES} for u in late}
    log(dict(phase="ridge", anc=anc, cov=cov))

    bus = Bus({n: dims[n] for n in S0}, a.dz).to(dev)
    train_bus(world, bus, S0, gen, a.steps_bus, a.B, lam_align=a.lam_align_bus, log=log)
    gates = torch.nn.ModuleDict({p: Gate(a.dz, a.C) for p in SITES}).to(dev)
    train_gate(world, bus, gates, S0, gen, a.steps_gate, a.B, a.K, log=log, consensus=a.consensus_gate)
    log(dict(phase="gate", theta={p: round(gates[p].theta.item(), 4) for p in SITES}))
    for u in late:
        bus.add(u, dims[u])
    bus.to(dev)
    onboard(world, bus, S0, late, gen, a.steps_onboard, a.B, rule=a.onboard_rule, lam_align=a.lam_align, log=log)
    for q in list(bus.parameters()) + list(gates.parameters()):
        q.requires_grad_(False)
    zbar_of = consensus_fn(bus, S0) if a.consensus_gate else None
    priv = Private(dims, a.Cex).to(dev)
    train_private(world, bus, gates, priv, gen, a.steps_private, a.B, a.Kex, log=log, zbar_of=zbar_of)
    for q in priv.parameters():
        q.requires_grad_(False)
    comps = Comps(world, a.C + a.Cex).to(dev)
    train_comps(world, bus, gates, priv, comps, gen, a.steps_comps, a.B, log=log, zbar_of=zbar_of)

    torch.save(dict(args=vars(a), S0=S0, late=late, norm={f"{n}|{p}": (mu.cpu(), s.cpu()) for (n, p), (mu, s) in world.norm.items()},
                    bus=bus.state_dict(), gates=gates.state_dict(), priv=priv.state_dict(), priv_theta=priv.theta,
                    comps=comps.state_dict(), ridge=ridge, anc=anc, cov=cov), f"{a.out}/state.pt")
    log(dict(phase="done"))


if __name__ == "__main__":
    main()
