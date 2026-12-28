"""Synthetic check of the toy-model formulation (not a result about transformers).

World: N models, F planted sparse features with a known membership matrix G[f, n].
Model n's activation = sum of its features along model-specific random directions.
We then run the proposed pipeline (linear bus -> shared gate dictionary -> presence
matrix -> late-joiner onboarding) and score it against G.
"""
import argparse, itertools, json, math
import torch

torch.set_num_threads(1)
P = argparse.ArgumentParser()
P.add_argument("--seed", type=int, default=0)
P.add_argument("--leak", type=float, default=0.0)       # trace amplitude of features a model does not have
P.add_argument("--norm", default="rms")                 # rms | whiten
P.add_argument("--dbus", type=int, default=64)
P.add_argument("--wd", type=float, default=1e-4)
P.add_argument("--steps", type=int, default=300)
P.add_argument("--mode", default="joint")               # joint | sweep
A = P.parse_args()
g = torch.Generator().manual_seed(A.seed)
N = 10

# ---------------- world ----------------
groups = []                                             # (name, member models)
groups += [("U", list(range(10)))] * 8                  # universal
groups += [("C", list(range(9)))] * 6                   # absent in model 9 (carry-less analogue)
groups += [("K", [0, 1, 2, 3])] * 2                     # cascade: reference family only
groups += [("K2", [0, 1, 2, 3, 4, 5, 6])] * 2           # partly learned by the shallow family
groups += [("L", [4, 5, 6, 7, 8, 9])] * 4               # round 4: shared only among models outside the reference family
for n in range(N):
    groups += [(f"P{n}", [n])] * 2                      # idiosyncratic
F = len(groups)
G = torch.zeros(F, N)
for f, (_, mem) in enumerate(groups):
    G[f, mem] = 1.0
dims = [96, 96, 96, 96, 48, 48, 48, 96, 96, 96]
kappa = torch.logspace(-0.5, 1.5, N)    # per-model activation scale (gauge test)


def sample(n_anchor):
    on = (torch.rand(n_anchor, F, generator=g) < 0.08).float()
    return on * (1.0 + 0.25 * torch.randn(n_anchor, F, generator=g).abs())


Mdir, gain = [], []
for n in range(N):
    M = torch.randn(dims[n], F, generator=g)
    Mdir.append(M / M.norm(dim=0, keepdim=True))
    gain.append(0.6 + 0.8 * torch.rand(F, generator=g))


def acts(S, n):
    amp = G[:, n] + A.leak * (1 - G[:, n])
    x = (S * amp * gain[n]) @ Mdir[n].T
    return kappa[n] * (x + 0.02 * torch.randn(x.shape, generator=g))


Str, Ste = sample(30000), sample(6000)
Xtr = [acts(Str, n) for n in range(N)]
Xte = [acts(Ste, n) for n in range(N)]

# ---------------- per-model standardisation ----------------
def fit_norm(X):
    mu = X.mean(0)
    Xc = X - mu
    if A.norm == "rms":
        s = Xc.pow(2).mean().sqrt()
        return lambda Y: (Y - mu) / s
    cov = Xc.T @ Xc / len(Xc)                            # paper-style regularised ZCA
    ev, V = torch.linalg.eigh(cov)
    W = V @ torch.diag((ev + 1e-2 * ev.mean()).rsqrt()) @ V.T
    return lambda Y: (Y - mu) @ W


norms = [fit_norm(Xtr[n]) for n in range(N)]
Ztr = [norms[n](Xtr[n]) for n in range(N)]
Zte = [norms[n](Xte[n]) for n in range(N)]


def fvu(x, xh):
    return (x - xh).pow(2).sum() / (x - x.mean(0)).pow(2).sum()


def ridge_fvu(src, u, lam=1e-2):
    """Test FVU of model u predicted linearly from the concatenated standardised activations of the models in src."""
    X, Y = torch.cat([Ztr[m] for m in src], 1), Ztr[u]
    X = torch.cat([X, torch.ones(len(X), 1)], 1)
    W = torch.linalg.solve(X.T @ X + lam * len(X) * torch.eye(X.shape[1]), X.T @ Y)
    Xt = torch.cat([torch.cat([Zte[m] for m in src], 1), torch.ones(len(Zte[u]), 1)], 1)
    return fvu(Zte[u], Xt @ W).item()


# ---------------- phase B: linear bus ----------------
class Bus(torch.nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = list(models)
        self.enc = torch.nn.ParameterDict({str(n): torch.nn.Parameter(torch.randn(A.dbus, dims[n]) / dims[n] ** 0.5) for n in models})
        self.dec = torch.nn.ParameterDict({str(n): torch.nn.Parameter(torch.randn(dims[n], A.dbus) / A.dbus ** 0.5) for n in models})

    def z(self, n, x):
        return x @ self.enc[str(n)].T

    def out(self, n, z):
        return z @ self.dec[str(n)].T


def train_bus(models, steps=None, bs=2048):
    bus = Bus(models)
    opt = torch.optim.AdamW(bus.parameters(), lr=3e-3, weight_decay=A.wd)
    for _ in range(steps or A.steps):
        idx = torch.randint(0, 30000, (bs,), generator=g)
        zs = {n: bus.z(n, Ztr[n][idx]) for n in models}
        loss = 0.0
        for n in models:
            x = Ztr[n][idx]
            loss = loss + fvu(x, bus.out(n, zs[n]))
            for m in models:
                if m != n:
                    loss = loss + fvu(x, bus.out(n, zs[m])) / (len(models) - 1)
        opt.zero_grad(); loss.backward(); opt.step()
    return bus


def onboard(bus, u, rule, lam=1.0, steps=600, bs=2048):
    """Add model u to a frozen bus. rule: 'paper' (self + latent pull to source centroid)
    or 'trans' (self + two-way translation against frozen source adapters)."""
    src = bus.models
    E = torch.nn.Parameter(torch.randn(A.dbus, dims[u]) / dims[u] ** 0.5)
    Dm = torch.nn.Parameter(torch.randn(dims[u], A.dbus) / A.dbus ** 0.5)
    opt = torch.optim.AdamW([E, Dm], lr=3e-3, weight_decay=A.wd)
    for _ in range(steps):
        idx = torch.randint(0, 30000, (bs,), generator=g)
        x = Ztr[u][idx]
        zu = x @ E.T
        with torch.no_grad():
            zsrc = [bus.z(m, Ztr[m][idx]) for m in src]
            c = torch.stack(zsrc).mean(0)
        loss = fvu(x, zu @ Dm.T)
        if rule == "paper":
            loss = loss + lam * (zu - c).pow(2).sum() / (c - c.mean(0)).pow(2).sum()
        else:
            for m, zm in zip(src, zsrc):
                loss = loss + (fvu(x, zm @ Dm.T) + fvu(Ztr[m][idx], bus.out(m, zu))) / len(src)
        opt.zero_grad(); loss.backward(); opt.step()
    return E.detach(), Dm.detach()


# ---------------- phase G: shared gate dictionary on bus states ----------------
def zscore(a):
    return (a - a.mean(1, keepdim=True)) / (a.var(1, keepdim=True, unbiased=False) + 1e-5).sqrt()


class Gate(torch.nn.Module):
    def __init__(self, C=64):
        super().__init__()
        self.W = torch.nn.Parameter(torch.randn(C, A.dbus) / A.dbus ** 0.5)
        self.b = torch.nn.Parameter(torch.zeros(C))
        self.Wd = torch.nn.Parameter(torch.randn(A.dbus, C) / C ** 0.5)
        self.bd = torch.nn.Parameter(torch.zeros(A.dbus))
        self.theta = None

    def pre(self, z):
        return torch.relu(zscore(z @ self.W.T + self.b))

    def code(self, z, K=None):
        s = self.pre(z)
        if K is not None:                                # pooled BatchTopK (training only)
            thr = s.flatten().topk(K * len(s)).values[-1]
            return s * (s >= thr)
        return s * (s > self.theta)                      # frozen threshold (every later use)

    def dec(self, gs):
        return gs @ self.Wd.T + self.bd


def train_gate(bus, K=4, steps=1500, bs=1024):
    gate = Gate()
    opt = torch.optim.Adam(gate.parameters(), lr=2e-3)
    ths = []
    src = bus.models
    with torch.no_grad():
        zsrc = {n: bus.z(n, Ztr[n]) for n in src}
    for t in range(steps):
        idx = torch.randint(0, 30000, (bs,), generator=g)
        s_all = torch.cat([gate.pre(zsrc[n][idx]) for n in src])      # pooled over anchors x source models
        thr = s_all.flatten().topk(K * len(s_all)).values[-1]
        gs_all = s_all * (s_all >= thr)
        loss = 0.0
        for k, n in enumerate(src):
            gs = gs_all[k * bs:(k + 1) * bs]
            loss = loss + fvu(Ztr[n][idx], bus.out(n, gate.dec(gs))) / len(src)
        opt.zero_grad(); loss.backward(); opt.step()
        if t > steps - 200:
            ths.append(gs_all[gs_all > 0].min().item())
    gate.theta = sum(ths) / len(ths)
    return gate


def auroc(score, label):
    pos, neg = score[label > 0.5], score[label < 0.5]
    return ((pos[:, None] > neg[None]).float().mean() + 0.5 * (pos[:, None] == neg[None]).float().mean()).item()


def evaluate(bus, extra=None, tag=""):
    """extra: {u: (E, D)} onboarded late joiners. Returns metrics dict."""
    models = bus.models + sorted(extra or {})
    enc = lambda n, x: bus.z(n, x) if n in bus.models else x @ extra[n][0].T
    dec = lambda n, z: bus.out(n, z) if n in bus.models else z @ extra[n][1].T
    with torch.no_grad():
        zt = {n: enc(n, Zte[n]) for n in models}
        self_f = {n: fvu(Zte[n], dec(n, zt[n])).item() for n in models}
        # gate trained on source bus states only
    gate = train_gate(bus)
    with torch.no_grad():
        codes = {n: gate.code(zt[n]) for n in models}
        l0 = {n: (codes[n] > 0).float().sum(1).mean().item() for n in models}
        dict_f = {n: fvu(Zte[n], dec(n, gate.dec(codes[n]))).item() for n in models}
        C = gate.W.shape[0]
        # match each planted feature to the gate feature that best tracks it in the models that have it
        best, mcc = [], []
        for f in range(F):
            mem = [n for n in models if G[f, n] > 0]
            if not mem:
                best.append(-1); mcc.append(float("nan")); continue
            s = torch.cat([Ste[:, f] for _ in mem])
            cc = torch.cat([codes[n] for n in mem])
            cs = (cc - cc.mean(0)) / (cc.std(0) + 1e-8)
            r = (cs * ((s - s.mean()) / s.std())[:, None]).mean(0)
            best.append(int(r.argmax())); mcc.append(r.max().item())
        # presence of matched feature i in model n: (a) firing recall on anchors where f is on,
        # (b) write share = RMS of the decoded write of feature i in model n
        fire, write = torch.zeros(F, len(models)), torch.zeros(F, len(models))
        for f in range(F):
            i = best[f]
            if i < 0:
                continue
            on = Ste[:, f] > 0
            for k, n in enumerate(models):
                fire[f, k] = (codes[n][on, i] > 0).float().mean() - (codes[n][~on, i] > 0).float().mean()
                w = dec(n, gate.Wd[:, i][None])[0]
                write[f, k] = w.norm() / (dims[n] ** 0.5)
        lab = G[:, models]
        keep = torch.tensor([b >= 0 for b in best])
        res = dict(tag=tag, self_fvu=self_f, dict_fvu=dict_f, l0=l0,
                   mcc_mean=float(torch.tensor([m for m in mcc if m == m]).mean()),
                   auroc_fire=auroc(fire[keep].flatten(), lab[keep].flatten()),
                   auroc_write=auroc(write[keep].flatten(), lab[keep].flatten()))
        # bus-state agreement between models on anchors, per pair (normalised)
        agree = []
        for n, m in itertools.combinations(models, 2):
            agree.append(((zt[n] - zt[m]).pow(2).sum() / (0.5 * (zt[n].pow(2).sum() + zt[m].pow(2).sum()))).item())
        res["latent_gap_mean"] = sum(agree) / len(agree)
        names = [gname for gname, _ in groups]
        shared = torch.tensor([not nm.startswith("P") for nm in names])
        isL = torch.tensor([nm == "L" for nm in names])
        res["recall"] = {n: fire[shared & ~isL & (G[:, n] > 0), k].mean().item() for k, n in enumerate(models)}
        res["recallL"] = {n: (fire[isL & (G[:, n] > 0), k].mean().item() if (isL & (G[:, n] > 0)).any() else float("nan")) for k, n in enumerate(models)}
        # reference for "shareable" regret: model n's dictionary FVU with the features matched to its own private planted features switched off
        ref = {}
        for k, n in enumerate(models):
            priv = [best[f] for f in range(F) if names[f] == f"P{n}" and best[f] >= 0]
            c2 = codes[n].clone(); c2[:, priv] = 0
            ref[n] = fvu(Zte[n], dec(n, gate.dec(c2))).item()
        res["ref"] = ref
        res["false"] = {n: (fire[shared & (G[:, n] < 1), k].mean().item() if (shared & (G[:, n] < 1)).any() else 0.0) for k, n in enumerate(models)}
    return res, fire, write, models


def short(d):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}


if A.mode == "joint":
    bus = train_bus(range(N))
    res, fire, write, models = evaluate(bus, tag="joint-all-10")
    out = short({k: v for k, v in res.items() if not isinstance(v, dict)})
    out["self_fvu_max"] = round(max(res["self_fvu"].values()), 3)
    out["dict_fvu"] = {n: round(v, 2) for n, v in res["dict_fvu"].items()}
    out["l0"] = {n: round(v, 1) for n, v in res["l0"].items()}
    print(json.dumps(out))
    # presence table by planted group (mean over features in the group), models as columns
    names = [gname for gname, _ in groups]
    for grp in ["U", "C", "K", "K2", "P0", "P9"]:
        rows = [f for f in range(F) if names[f] == grp]
        print(grp.ljust(3), "fire ", " ".join(f"{fire[rows].mean(0)[k]:.2f}" for k in range(len(models))))
else:
    bus = train_bus(range(N))
    res, fire, write, models = evaluate(bus, tag="joint")
    print(json.dumps(dict(tag="joint", dict={n: round(v, 3) for n, v in res["dict_fvu"].items()},
                          recall={n: round(v, 3) for n, v in res["recall"].items()},
                          false={n: round(v, 3) for n, v in res["false"].items()},
                          recallL={n: round(v, 3) for n, v in res["recallL"].items()},
                          ref={n: round(v, 3) for n, v in res["ref"].items()})), flush=True)
    # late-joiner experiment: which initial sets leave late joiners well served?
    for name, S0 in [("same-family {0,1,2,3}", [0, 1, 2, 3]), ("mixed {0,1,4,7}", [0, 1, 4, 7]), ("two {0,1}", [0, 1])]:
        cov = {u: round(1 - ridge_fvu(S0, u), 3) for u in range(N) if u not in S0}
        anc = round(min(1 - ridge_fvu([m], n) for n in S0 for m in S0 if m != n), 3)
        print(json.dumps(dict(tag=f"{name}|ridge", anc=anc, cov=cov)), flush=True)
        bus = train_bus(S0)
        for rule in ["paper", "trans"]:
            late = {u: onboard(bus, u, rule) for u in range(N) if u not in S0}
            res, fire, write, models = evaluate(bus, late, tag=f"{name}|{rule}")
            lj = sorted(late)
            print(json.dumps(dict(tag=res["tag"],
                                  self={u: round(res["self_fvu"][u], 3) for u in lj},
                                  dict={u: round(res["dict_fvu"][u], 3) for u in lj},
                                  recall={u: round(res["recall"][u], 3) for u in lj},
                                  recallL={u: round(res["recallL"][u], 3) for u in lj},
                                  false={u: round(res["false"][u], 3) for u in lj})), flush=True)
