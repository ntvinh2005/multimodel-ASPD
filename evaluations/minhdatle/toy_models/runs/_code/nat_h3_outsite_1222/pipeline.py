"""Toy multi-model ASPD, design 2: ONE on/off pattern per anchor for all models (Section 4 of toy_model_formulation.tex).

Stages, each on fresh discovery inputs with the ten toy models frozen:
  norms : per model, site and layer: mean vector and one scalar RMS (encoder input only; an affine map that the
          learned projection can absorb). The reconstruction TARGET is v3.1's: each layer's raw vector scaled to
          unit length per anchor (spec section 6).
  ridge : pairwise ridge floors, anchoring Anc(S0) and coverage Cov(u | S0) (predictors of regret; nothing trains on them)
  dict  : the encoder over the initial set S0 (per-model packer and intra-model transformer, cross-model transformer,
          one readout: v3.1 at toy size) and the per-model, per-layer decoders of S0
  late  : decoders of every model outside S0, on the frozen pattern computed from S0. A late model is never encoded:
          every model sees the same input, so it inherits the pattern.
  comps : rank-one components of every matrix of every model, switched by the detached binary pattern
--schedule staged   : dict, then late, then comps for every model on the frozen pattern (the default so far)
--schedule together : as in v3.1, the components of the initial models train in the same steps as the encoder and
                      decoders, on the detached support of that step's BatchTopK. No gradient of the internal loss
                      reaches the encoder in either schedule. Late models are staged in both.
Models may differ in width: every per-layer operation takes the model's own width.
The design that run 1 used (one gate per model through linear adapters, private blocks) is in v1/.
Evaluation is in evaluate.py.
"""
import argparse, json, math, os, time
import torch
import torch.nn.functional as F
import model as M, taskdef

SITE_MODES = {
    "pre_mid": {
        "PRE": ("q_proj", "k_proj", "v_proj"),
        "MID": ("o_proj", "gate_proj", "up_proj", "down_proj"),
    },
    "four_site": {
        "PRE": ("q_proj", "k_proj", "v_proj"),
        "ATTN_OUT": ("o_proj",),
        "MLP_IN": ("gate_proj", "up_proj"),
        "MLP_POST": ("down_proj",),
    },
    "four_site_out": {
        "PRE": ("q_proj", "k_proj", "v_proj"),
        "ATTN_WRITE": ("o_proj",),
        "MLP_IN": ("gate_proj", "up_proj"),
        "MLP_WRITE": ("down_proj",),
    },
}
SITES = ("PRE", "MID")
MATS = SITE_MODES["pre_mid"]
SITE_OF = {m: p for p in SITES for m in MATS[p]}
EPS = 1e-5


def site_spec(mode="pre_mid"):
    if mode not in SITE_MODES:
        raise SystemExit(f"unknown site_mode {mode!r}")
    mats = SITE_MODES[mode]
    sites = tuple(mats.keys())
    site_of = {m: p for p in sites for m in mats[p]}
    return sites, mats, site_of


def fvu(x, xh):
    """Fraction of variance unexplained: centred per coordinate, sums taken before the ratio (as in v3.1).
    Where the target does not vary over the anchors (the first layer's attention input when only the answer
    positions are anchors: one token, rotary positions), the error is divided by the target's energy instead,
    so that the constant is still learned and the ratio stays finite."""
    den, en = (x - x.mean(0)).pow(2).sum(), x.pow(2).sum()
    return (x - xh).pow(2).sum() / torch.where(den > 1e-8 * en, den, en).clamp_min(1e-12)


def fvu_layers(x, xh, d, keep=None):
    """Mean over layers of the per-layer FVU: every (model, layer) target counts the same, as in v3.1.
    x, xh: [A, L*d], layer l in columns l*d..(l+1)*d; d is the width of that model.
    keep: optional [L] bools; a layer marked False is left out of the sum (the divisor stays L)."""
    L = x.shape[1] // d
    return sum(fvu(x[:, l * d:(l + 1) * d], xh[:, l * d:(l + 1) * d]) for l in range(L) if keep is None or keep[l]) / L


def varies(x, d):
    """Per layer of a target [A, L*d]: does it vary over the anchors at all? False for the first layer's attention
    input when only the answer positions are anchors (one token, rotary positions: the same vector everywhere)."""
    h = x.view(len(x), -1, d)
    return ((h - h.mean(0)).pow(2).sum((0, 2)) > 1e-8 * h.pow(2).sum((0, 2))).tolist()


def cosine(step, steps, warm=200):
    return min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))


# ----------------------------------------------------------------------------- frozen models with taps
class Tap:
    """A frozen toy model. Captures the raw activation at each site (pre_mid: PRE before input_layernorm,
    MID before post_attention_layernorm; four_site: PRE, ATTN_OUT entering o_proj, MLP_IN before
    post_attention_layernorm, MLP_POST entering down_proj; four_site_out: PRE, ATTN_WRITE leaving o_proj,
    MLP_IN before post_attention_layernorm, MLP_WRITE leaving down_proj), and optionally the input x and
    output y of every matrix. `edit` rewrites matrix outputs."""

    def __init__(self, n, run_dir, dev, spec, site_mode="pre_mid"):
        self.n, self.spec, self.site_mode = n, spec, site_mode
        self.sites, self.mats_of, self.site_of = site_spec(site_mode)
        self.group, self.L, self.rule, self.d = spec["group"], spec["layers"], spec["rule"], spec["d"]
        self.measured = spec.get("measured", False)         # pop_v1's one-layer group: cascade use is measured, not planted
        self.net = M.load(n, run_dir, dev)
        self.dim = self.L * self.d
        self.store, self.want_xy, self.edit = {}, False, None
        self.pos = None                                     # token positions that are anchors; None: every position
        mid_site = "MLP_IN" if "MLP_IN" in self.sites else "MID"
        for l, layer in enumerate(self.net.model.layers):
            layer.input_layernorm.register_forward_pre_hook(self._res(l, "PRE"))
            layer.post_attention_layernorm.register_forward_pre_hook(self._res(l, mid_site))
            for m in self.site_of:
                mod = getattr(layer.self_attn, m) if m in ("q_proj", "k_proj", "v_proj", "o_proj") else getattr(layer.mlp, m)
                mod.register_forward_hook(self._mat((l, m)))
        self.mats = [(l, m) for l in range(self.L) for m in self.site_of]

    def site_d(self, p):
        return self.spec["d_ff"] if p == "MLP_POST" else self.d

    def site_dim(self, p):
        return self.L * self.site_d(p)

    def _res(self, l, p):
        def hook(mod, args):
            self.store[("h", l, p)] = args[0]
        return hook

    def _mat(self, j):
        l, m = j
        in_site = "ATTN_OUT" if (m == "o_proj" and "ATTN_OUT" in self.sites) else (
                  "MLP_POST" if (m == "down_proj" and "MLP_POST" in self.sites) else None)
        out_site = "ATTN_WRITE" if (m == "o_proj" and "ATTN_WRITE" in self.sites) else (
                   "MLP_WRITE" if (m == "down_proj" and "MLP_WRITE" in self.sites) else None)

        def hook(mod, args, out):
            if in_site is not None:
                self.store[("h", l, in_site)] = args[0]
            if out_site is not None:
                self.store[("h", l, out_site)] = out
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
        sel = (lambda t: t) if self.pos is None else (lambda t: t[:, self.pos])
        res = {p: torch.cat([sel(self.store[("h", l, p)]) for l in range(self.L)], -1).flatten(0, 1).float() for p in self.sites}
        xy = {j: (sel(self.store[("x", j)]).flatten(0, 1), sel(self.store[("y", j)]).flatten(0, 1)) for j in self.mats} if want_xy else None
        return logits, res, xy


class World:
    def __init__(self, run_dir, dev, models=None, anchors="all", site_mode="pre_mid"):
        self.dev, self.site_mode = dev, site_mode
        self.sites, self.mats_of, self.site_of = site_spec(site_mode)
        self.pop = M.population(run_dir)
        self.task = taskdef.for_population(self.pop)            # addition unless the population's specs name another task
        self.taps = {n: Tap(n, run_dir, dev, self.pop[n], site_mode=site_mode) for n in (models or sorted(self.pop))}
        self.models = list(self.taps)
        # anchors: "all" = every token position (v3.1); "answer" = only the task's answer positions. Everything
        # the decomposition sees (encoder inputs, targets, matrix inputs and outputs) is then taken at those positions.
        self.anchors, self.pos = anchors, None
        if anchors == "answer":
            self.pos = torch.arange(self.task.QUERY.start, self.task.QUERY.stop, device=dev)
            for t in self.taps.values():
                t.pos = self.pos
        elif anchors != "all":
            raise SystemExit(f"unknown anchors {anchors!r}")
        self.norm = {}                                      # (n, p) -> (mean vector, per-coordinate scale: one scalar per layer)

    def inputs(self, B, split, gen):
        r = self.task.sample(B, split, gen, self.dev)
        return r, self.task.tokens(r)

    def fit_norms(self, gen, batches=20, B=512):
        acc = {(n, p): [0, 0.0, 0.0] for n in self.models for p in self.sites}
        for _ in range(batches):
            _, x = self.inputs(B, "discovery", gen)
            for n in self.models:
                _, res, _ = self.taps[n].run(x)
                for p in self.sites:
                    a = acc[(n, p)]
                    a[0] += len(res[p]); a[1] = a[1] + res[p].sum(0).double(); a[2] = a[2] + res[p].pow(2).sum(0).double()
        stats = {}
        for (n, p), (cnt, s1, s2) in acc.items():
            mu = s1 / cnt
            var = (s2 / cnt - mu.pow(2)).clamp_min(0)
            d = self.taps[n].site_d(p)
            v, m2 = var.view(-1, d).mean(1), mu.pow(2).view(-1, d).mean(1)
            s = torch.where(v > 1e-8 * m2, v.sqrt(), torch.ones_like(v)).clamp_min(1e-8)   # one scalar per layer; 1 where nothing varies
            self.norm[(n, p)] = (mu.float(), s.repeat_interleave(d).float())
            stats[f"{n}|{p}"] = dict(rms_by_layer=[round(v, 4) for v in s.tolist()])
        return stats

    @staticmethod
    def target(res, d):
        """The v3.1 activation target: every layer's raw vector divided by its own L2 norm at that anchor
        (h / max(|h|, 1e-6)). Multiplied by sqrt(d) so its entries are of order one; FVU does not see the factor."""
        h = res.view(len(res), -1, d)
        return (h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6) * d ** 0.5).reshape(len(res), -1)

    def states(self, x, models=None, want_xy=False):
        """-> rt[n][p] encoder inputs [B*T, L_n*D] (each layer centred and divided by its scalar),
        tg[n][p] reconstruction targets (each layer at unit length per anchor), logits[n], xy[n]."""
        rt, tg, lg, xy = {}, {}, {}, {}
        for n in (models or self.models):
            tap = self.taps[n]
            lg[n], res, xy[n] = tap.run(x, want_xy=want_xy)
            rt[n] = {p: (res[p] - self.norm[(n, p)][0]) / self.norm[(n, p)][1] for p in self.sites}
            tg[n] = {p: self.target(res[p], tap.site_d(p)) for p in self.sites}
        return rt, tg, lg, xy


# ----------------------------------------------------------------------------- ridge floors, anchoring, coverage
def ridge_table(world, gen, groups, batches=24, B=512, lam=1e-3):
    """groups: {name: (source model list, target model)} -> validation FVU of the ridge map per site."""
    out, acc = {}, {}
    for _ in range(batches):
        _, x = world.inputs(B, "discovery", gen)
        rt, _, _, _ = world.states(x)
        for name, (src, tgt) in groups.items():
            for p in world.sites:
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
        _, x = world.inputs(B, "validation", gen)
        rt, _, _, _ = world.states(x)
        for name, (src, tgt) in groups.items():
            for p in world.sites:
                X = torch.cat([rt[m][p] for m in src] + [torch.ones(len(rt[tgt][p]), 1, device=world.dev)], 1)
                Y = rt[tgt][p]
                num[(name, p)] = num.get((name, p), 0) + (Y - X @ W[(name, p)]).pow(2).sum().item()
                den[(name, p)] = den.get((name, p), 0) + (Y - Y.mean(0)).pow(2).sum().item()
    for (name, p) in num:
        out.setdefault(name, {})[p] = num[(name, p)] / max(den[(name, p)], 1e-12)
    return out


# ----------------------------------------------------------------------------- the encoder: one pattern for all models
def batch_topk(s, K):
    """Keep the K * (number of anchors) largest entries of the whole pool."""
    k = min(K * len(s), s.numel())
    thr = s.flatten().topk(k).values[-1].clamp_min(1e-12)
    return s * (s >= thr), thr


def _transformer(width, layers, heads):
    layer = torch.nn.TransformerEncoderLayer(d_model=width, nhead=heads, dim_feedforward=4 * width, batch_first=True,
                                             norm_first=True, dropout=0.0, activation="gelu")
    return torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class Encoder(torch.nn.Module):
    """The v3.1 encoder (aspd/multimodel/v3/encoder.py) at toy size, for one site.
    Per initial model: learned linear packer of its concatenated layers into `tokens` tokens, then its own transformer.
    All models' tokens go into one sequence in a fixed order, with a zero separator between models and a one-hot
    identity channel per model and per separator; a linear adapter; a cross-model transformer; pooling/readout
    ("mean": mean over tokens [v3.1]; "flatten": concatenate all N*tokens model tokens; "multi_query": K_q learned
    attention queries over the cross-model sequence) to C scores; z-score over the C features of the anchor; ReLU.
    The modules stay in training mode everywhere (dropout is 0), so training and evaluation take the same code path."""

    def __init__(self, S0, dims, C, width=128, tokens=2, intra_layers=2, cross_layers=2, heads=4,
                 readout="mean", readout_queries=4, gate_mode="shared", subgate_ratio=0.5, subgate_pool_mult=2.0):
        super().__init__()
        if readout not in ("mean", "flatten", "multi_query"):
            raise ValueError(f"unknown readout {readout!r}")
        if gate_mode not in ("shared", "subgate_max", "subgate_rms", "subgate_permodel"):
            raise ValueError(f"unknown gate_mode {gate_mode!r}")
        if gate_mode != "shared" and readout != "mean":
            raise ValueError(f"gate_mode={gate_mode!r} requires readout='mean', got {readout!r}")
        if subgate_pool_mult < 1.0:
            raise ValueError(f"subgate_pool_mult must be >= 1.0, got {subgate_pool_mult}")
        self.S0, self.a, self.w, self.C = [int(n) for n in S0], tokens, width, C
        self.readout_mode, self.readout_queries = readout, readout_queries
        self.gate_mode, self.subgate_ratio = gate_mode, float(subgate_ratio)
        self.subgate_pool_mult = float(subgate_pool_mult)
        self.pack = torch.nn.ModuleDict({str(n): torch.nn.Linear(dims[n], tokens * width) for n in self.S0})
        self.intra = torch.nn.ModuleDict({str(n): _transformer(width, intra_layers, heads) for n in self.S0})
        N = len(self.S0)
        ids, tok_idx = [], []
        for k in range(N):
            tok_idx += list(range(len(ids), len(ids) + tokens))
            ids += [k] * tokens
            if k < N - 1:
                ids.append(N + k)                            # separator after model k
        self.register_buffer("ident", F.one_hot(torch.tensor(ids), 2 * N - 1).float())      # [N*a + N-1, 2N-1]
        self.adapter = torch.nn.Linear(width + 2 * N - 1, width)
        self.cross = _transformer(width, cross_layers, heads)
        if readout == "mean":
            self.readout = torch.nn.Linear(width, C)
        elif readout == "flatten":
            self.register_buffer("tok_idx", torch.tensor(tok_idx, dtype=torch.long))
            self.readout = torch.nn.Linear(N * tokens * width, C)
        elif readout == "multi_query":
            if readout_queries < 1:
                raise ValueError(f"readout_queries must be >= 1, got {readout_queries}")
            self.queries = torch.nn.Parameter(torch.randn(readout_queries, width) / width ** 0.5)
            self.readout = torch.nn.Linear(readout_queries * width, C)
        self.register_buffer("theta", torch.tensor(float("nan")))   # frozen threshold, set after training
        if gate_mode == "subgate_permodel":
            self.register_buffer("theta_model", torch.full((N,), float("nan")))
        self.register_buffer("idle", torch.zeros(C))                 # pools since the feature last fired

    def _encode_seq(self, r):
        A = r[self.S0[0]].shape[0]
        toks = []
        for k, n in enumerate(self.S0):
            toks.append(self.intra[str(n)](self.pack[str(n)](r[n]).view(A, self.a, self.w)))
            if k < len(self.S0) - 1:
                toks.append(toks[-1].new_zeros(A, 1, self.w))
        seq = torch.cat([torch.cat(toks, 1), self.ident.expand(A, -1, -1)], -1)
        return self.cross(self.adapter(seq))

    def scores_per_model(self, r):
        """r: {n: [A, L_n*D]} -> (S [A, C], s_by_m [A, N, C]) using the shared readout per model block."""
        h = self._encode_seq(r)
        stride = self.a + 1
        h_models = torch.stack([h[:, k * stride:k * stride + self.a].mean(1) for k in range(len(self.S0))], dim=1)
        s_by_m = torch.relu(F.layer_norm(self.readout(h_models), (self.C,), eps=EPS))
        if self.gate_mode == "subgate_max":
            S = s_by_m.max(dim=1).values
        else:
            ms = s_by_m.pow(2).mean(dim=1)
            S = torch.where(ms > 0, ms.clamp_min(1e-24).sqrt(), torch.zeros_like(ms))
        return S, s_by_m

    def scores(self, r):
        """r: {n: [A, L_n*D]} standardised states of the initial models at this site -> s [A, C] >= 0."""
        if self.gate_mode != "shared":
            return self.scores_per_model(r)[0]
        h = self._encode_seq(r)
        A = h.shape[0]
        if self.readout_mode == "mean":
            pooled = h.mean(1)
        elif self.readout_mode == "flatten":
            pooled = h[:, self.tok_idx].reshape(A, -1)
        else:
            attn = F.softmax((self.queries @ h.transpose(-1, -2)) / self.w ** 0.5, dim=-1)
            pooled = (attn @ h).reshape(A, -1)
        return torch.relu(F.layer_norm(self.readout(pooled), (self.C,), eps=EPS))

    def code(self, r, chunk=8192):
        """Every use after training: the frozen threshold, so one anchor's pattern never depends on the other anchors."""
        if self.gate_mode == "subgate_permodel":
            return self.code_by_model(r, self.S0, chunk=chunk)[0]
        A = r[self.S0[0]].shape[0]
        out = []
        for i in range(0, A, chunk):
            s = self.scores({n: r[n][i:i + chunk] for n in self.S0})
            out.append(s * (s > self.theta))
        return torch.cat(out)

    def code_by_model(self, r, models, chunk=8192):
        """-> (c_union [A, C], {n: c_n [A, C] for n in models}) under the frozen threshold."""
        models = list(models)
        if self.gate_mode == "shared":
            c = self.code(r, chunk=chunk)
            return c, {n: c for n in models}
        A = r[self.S0[0]].shape[0]
        u_out = []
        s0_pos = {n: k for k, n in enumerate(self.S0)}
        m_out = {n: [] for n in models if n in s0_pos}
        if self.gate_mode == "subgate_permodel":
            for i in range(0, A, chunk):
                S, s_by_m = self.scores_per_model({n: r[n][i:i + chunk] for n in self.S0})
                M_cand = S > self.theta
                M_used = torch.zeros_like(M_cand)
                for n, k in s0_pos.items():
                    sk = s_by_m[:, k]
                    mk = M_cand & (sk > self.theta_model[k])
                    M_used = M_used | mk
                    if n in m_out:
                        m_out[n].append(sk * mk)
                u_out.append(S * M_used)
        else:
            sub_thr = self.subgate_ratio * self.theta
            for i in range(0, A, chunk):
                S, s_by_m = self.scores_per_model({n: r[n][i:i + chunk] for n in self.S0})
                M_union = S > self.theta
                u_out.append(S * M_union)
                for n, k in s0_pos.items():
                    if n in m_out:
                        sk = s_by_m[:, k]
                        m_out[n].append(sk * (M_union & (sk > sub_thr)))
        c_union = torch.cat(u_out)
        return c_union, {n: (torch.cat(m_out[n]) if n in m_out else c_union) for n in models}


@torch.no_grad()
def pattern(enc, rt, S0, sites=None):
    """-> {p: code [A, C]} union/shared pattern (positive where the feature is on)."""
    return {p: enc[p].code({n: rt[n][p] for n in S0}) for p in (sites or tuple(enc.keys()))}


@torch.no_grad()
def pattern_by_model(enc, rt, S0, models, sites=None):
    """-> {p: {n: code_n [A, C] for n in models}} using each initial model's sub-gate when gate_mode != 'shared'."""
    return {p: enc[p].code_by_model({n: rt[n][p] for n in S0}, models)[1] for p in (sites or tuple(enc.keys()))}


class Decoders(torch.nn.Module):
    """One decoder per model and site from the shared code to that model's target. Rows l*d..(l+1)*d are the
    decoder of layer l (d: that model's site width). Column norms are free: a feature a model lacks can get a column
    near zero there."""

    def __init__(self, C, sites=SITES):
        super().__init__()
        self.C, self.sites = C, tuple(sites)
        self.W, self.b = torch.nn.ParameterDict(), torch.nn.ParameterDict()

    def add(self, n, tap_or_dim, d=None):
        for p in self.sites:
            dim = tap_or_dim.site_dim(p) if d is None else tap_or_dim
            dp = tap_or_dim.site_d(p) if d is None else d
            W = torch.randn(dim // dp, dp, self.C)
            W = (W / W.norm(dim=1, keepdim=True)).reshape(dim, self.C)
            self.W[f"{n}|{p}"] = torch.nn.Parameter(W.clone())
            self.b[f"{n}|{p}"] = torch.nn.Parameter(torch.zeros(dim))

    def out(self, n, p, g):
        return g @ self.W[f"{n}|{p}"].T + self.b[f"{n}|{p}"]

    def params(self, models):
        return [q for n in models for p in self.sites for q in (self.W[f"{n}|{p}"], self.b[f"{n}|{p}"])]


def internal_loss(world, comps, xy, gb, models):
    """Per site: mean FVU of the matrix outputs over the matrices of `models`. gb: binary, detached pattern
    ({p: [A, C]} or {p: {n: [A, C]}})."""
    tot, cnt = {p: 0.0 for p in world.sites}, {p: 0 for p in world.sites}
    for n in models:
        for j in world.taps[n].mats:
            p = world.site_of[j[1]]
            xx, yy = xy[n][j]
            gb_np = gb[p][n] if isinstance(gb[p], dict) else gb[p]
            tot[p] = tot[p] + fvu(yy.float(), comps.yhat(n, j, xx.float(), gb_np)); cnt[p] += 1
    return {p: tot[p] / cnt[p] for p in world.sites}


def train_dict(world, enc, dec, S0, gen, steps, B, K, lr=1e-3, lam_aux=1 / 32, k_aux=None, dead_after=320, log=None,
               comps=None, lr_comps=2e-3, int_grad_weight=0.0, ste_temp=0.25):
    """Encoder and decoders of the initial models: activation FVU per (model, layer), BatchTopK over the pool, AuxK.
    AuxK as in v3.1: weight 1/32, features dead for 320 pools, top C/4 of their scores (v3.1: 2048 of 8192).
    With `comps` (schedule `together`), the components of the initial models train in the same steps on the detached
    support of this step's BatchTopK. When `int_grad_weight > 0`, boundary-aware straight-through internal FVU also
    sends gradient to the encoder (with detached component factors)."""
    sites = world.sites
    w_site = 1.0 / len(sites)
    k_aux = max(1, k_aux or dec.C // 4)
    has_subgate = any(enc[p].gate_mode != "shared" for p in sites)
    params = [q for p in sites for q in enc[p].parameters()] + dec.params(S0)
    opt = torch.optim.Adam(params, lr=lr)
    opt_c = torch.optim.Adam(comps.params(S0), lr=lr_comps) if comps is not None else None
    hist = {p: [] for p in sites}
    hist_m = {p: [[] for _ in enc[p].S0] for p in sites if enc[p].gate_mode == "subgate_permodel"}
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * cosine(step, steps)
        _, x = world.inputs(B, "discovery", gen)
        rt, tg, _, xy = world.states(x, S0, want_xy=comps is not None)
        opt.zero_grad(set_to_none=True)
        rec, auxv, l0, l0_model, gbin = {}, 0.0, {}, {}, {}
        for p in sites:
            E = enc[p]
            dead = E.idle > dead_after
            lp, la = 0.0, 0.0
            if E.gate_mode == "shared":
                s = E.scores({n: rt[n][p] for n in S0})
                g, thr = batch_topk(s, K)
                if dead.any():                               # AuxK: dead features reconstruct the detached remainder
                    sd = s[:, dead]
                    top = sd.topk(min(k_aux, sd.shape[1]), dim=1)
                    aux = torch.zeros_like(sd).scatter(1, top.indices, top.values)
                for n in S0:
                    d = world.taps[n].site_d(p)
                    rh = dec.out(n, p, g)
                    lp = lp + fvu_layers(tg[n][p], rh, d) / len(S0)
                    if dead.any():
                        e = (tg[n][p] - rh).detach()
                        # AuxK has nothing to reconstruct on a layer whose target is constant: the remainder there is
                        # (near) zero and dividing by its variance would let this term swamp the loss
                        la = la + fvu_layers(e, aux @ dec.W[f"{n}|{p}"][:, dead].T, d, varies(tg[n][p], d)) / len(S0)
                if comps is not None and int_grad_weight > 0:
                    gb_p = (g > 0).float()
                    sig = torch.sigmoid((s - thr.detach()) / ste_temp)
                    g_ste = gb_p + (sig - sig.detach())
                with torch.no_grad():
                    E.idle.add_(1); E.idle[(g > 0).any(0)] = 0
                    hist[p].append(thr.item())
                    l0[p] = round((g > 0).float().sum(1).mean().item(), 2)
                    gbin[p] = (g > 0).float()
            elif E.gate_mode == "subgate_permodel":
                S, s_by_m = E.scores_per_model({n: rt[n][p] for n in E.S0})
                k_pool = min(E.C, max(K, int(round(E.subgate_pool_mult * K))))
                g_pool, thr = batch_topk(S, k_pool)
                M_cand = g_pool > 0
                M_used = torch.zeros_like(M_cand)
                thr_models = []
                gbin_p = {}
                g_ste = {} if (comps is not None and int_grad_weight > 0) else None
                if g_ste is not None:
                    sig_union = torch.sigmoid((S - thr.detach()) / ste_temp)
                for k, n in enumerate(E.S0):
                    sk = s_by_m[:, k]
                    g_n, thr_k = batch_topk(sk * M_cand.float(), K)
                    mask_k = g_n > 0
                    M_used = M_used | mask_k
                    thr_models.append(thr_k.item())
                    d = world.taps[n].site_d(p)
                    rh = dec.out(n, p, g_n)
                    lp = lp + fvu_layers(tg[n][p], rh, d) / len(E.S0)
                    if dead.any():
                        sd = sk[:, dead]
                        top = sd.topk(min(k_aux, sd.shape[1]), dim=1)
                        aux = torch.zeros_like(sd).scatter(1, top.indices, top.values)
                        e = (tg[n][p] - rh).detach()
                        la = la + fvu_layers(e, aux @ dec.W[f"{n}|{p}"][:, dead].T, d, varies(tg[n][p], d)) / len(E.S0)
                    gb_n = mask_k.float()
                    gbin_p[n] = gb_n
                    if g_ste is not None:
                        sig_sub = torch.sigmoid((sk - thr_k.detach()) / ste_temp)
                        prod = sig_union * sig_sub
                        g_ste[n] = gb_n + (prod - prod.detach())
                with torch.no_grad():
                    E.idle.add_(1); E.idle[M_used.any(0)] = 0
                    hist[p].append(thr.item())
                    for k, tk_val in enumerate(thr_models):
                        hist_m[p][k].append(tk_val)
                    l0[p] = round(M_used.float().sum(1).mean().item(), 2)
                    l0_model[p] = round(sum(v.sum(1).mean().item() for v in gbin_p.values()) / len(E.S0), 2)
                    gbin[p] = gbin_p
            else:
                S, s_by_m = E.scores_per_model({n: rt[n][p] for n in E.S0})
                g_union, thr = batch_topk(S, K)
                M_union = g_union > 0
                M_used = torch.zeros_like(M_union)
                sub_thr = E.subgate_ratio * thr
                gbin_p = {}
                g_ste = {} if (comps is not None and int_grad_weight > 0) else None
                if g_ste is not None:
                    sig_union = torch.sigmoid((S - thr.detach()) / ste_temp)
                for k, n in enumerate(E.S0):
                    sk = s_by_m[:, k]
                    mask_k = M_union & (sk >= sub_thr)
                    M_used = M_used | mask_k
                    g_n = sk * mask_k.float()
                    d = world.taps[n].site_d(p)
                    rh = dec.out(n, p, g_n)
                    lp = lp + fvu_layers(tg[n][p], rh, d) / len(E.S0)
                    if dead.any():
                        sd = sk[:, dead]
                        top = sd.topk(min(k_aux, sd.shape[1]), dim=1)
                        aux = torch.zeros_like(sd).scatter(1, top.indices, top.values)
                        e = (tg[n][p] - rh).detach()
                        la = la + fvu_layers(e, aux @ dec.W[f"{n}|{p}"][:, dead].T, d, varies(tg[n][p], d)) / len(E.S0)
                    gb_n = mask_k.float()
                    gbin_p[n] = gb_n
                    if g_ste is not None:
                        sig_sub = torch.sigmoid((sk - sub_thr.detach()) / ste_temp)
                        prod = sig_union * sig_sub
                        g_ste[n] = gb_n + (prod - prod.detach())
                with torch.no_grad():
                    E.idle.add_(1); E.idle[M_used.any(0)] = 0
                    hist[p].append(thr.item())
                    l0[p] = round(M_union.float().sum(1).mean().item(), 2)
                    l0_model[p] = round(sum(v.sum(1).mean().item() for v in gbin_p.values()) / len(E.S0), 2)
                    gbin[p] = gbin_p
            if comps is not None and int_grad_weight > 0:
                li_enc_p, cnt_p = 0.0, 0
                for n in S0:
                    gn_ste = g_ste[n] if isinstance(g_ste, dict) else g_ste
                    for l in range(world.taps[n].L):
                        for m_name in world.mats_of[p]:
                            xx, yy = xy[n][(l, m_name)]
                            li_enc_p = li_enc_p + fvu(yy.float(), comps.yhat_detached_factors(n, (l, m_name), xx.float(), gn_ste))
                            cnt_p += 1
                li_enc_p = li_enc_p / max(1, cnt_p)
                (w_site * (lp + lam_aux * la + int_grad_weight * li_enc_p)).backward()
            else:
                (w_site * (lp + lam_aux * la)).backward()
            rec[p] = float(lp); auxv += float(la)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        row = dict(phase="dict", step=step, act_fvu={p: round(v, 4) for p, v in rec.items()}, aux=round(auxv, 4),
                   dead={p: int((enc[p].idle > dead_after).sum()) for p in sites}, l0=l0)
        if has_subgate:
            row["l0_model"] = l0_model
        if comps is not None:
            for g in opt_c.param_groups:
                g["lr"] = lr_comps * cosine(step, steps)
            li = internal_loss(world, comps, xy, gbin, S0)
            opt_c.zero_grad(set_to_none=True); (w_site * sum(li.values())).backward(); opt_c.step()
            row["int_fvu"] = {p: round(float(v), 4) for p, v in li.items()}
        if log is not None and (step % 500 == 0 or step == 100 or step == steps - 1):
            log(row)
    for p in sites:
        if hist[p]:
            enc[p].theta.fill_(sum(hist[p][-200:]) / len(hist[p][-200:]))
        if p in hist_m:
            for k, hk in enumerate(hist_m[p]):
                if hk:
                    enc[p].theta_model[k] = sum(hk[-200:]) / len(hk[-200:])


def train_late(world, enc, dec, S0, late, gen, steps, B, lr=2e-3, log=None):
    """Decoders of the models outside S0 on the frozen pattern of S0. Nothing else moves."""
    if not late:
        return
    sites = world.sites
    opt = torch.optim.Adam(dec.params(late), lr=lr)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * cosine(step, steps)
        _, x = world.inputs(B, "discovery", gen)
        rt, tg, _, _ = world.states(x)
        gm = pattern_by_model(enc, rt, S0, late, sites)
        per = {u: sum(fvu_layers(tg[u][p], dec.out(u, p, gm[p][u]), world.taps[u].site_d(p)) for p in sites) / len(sites) for u in late}
        loss = sum(per.values())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if log is not None and (step % 500 == 0 or step == steps - 1):
            log(dict(phase="late", step=step, act_fvu={u: round(float(v), 4) for u, v in per.items()}))


# ----------------------------------------------------------------------------- rank-one components
class Comps(torch.nn.Module):
    """P_{j,i} = u_{j,i} v_{j,i}^T for every matrix j of every model; u is unit norm."""

    def __init__(self, world, C):
        super().__init__()
        self.V, self.U, self.b = (torch.nn.ParameterDict() for _ in range(3))
        for n, tap in world.taps.items():
            for (l, m) in tap.mats:
                lin = getattr(tap.net.model.layers[l].self_attn if m in ("q_proj", "k_proj", "v_proj", "o_proj") else tap.net.model.layers[l].mlp, m)
                k = f"{n}|{l}|{m}"
                self.V[k] = torch.nn.Parameter(torch.randn(C, lin.in_features) / lin.in_features ** 0.5)
                self.U[k] = torch.nn.Parameter(torch.randn(C, lin.out_features))
                self.b[k] = torch.nn.Parameter(torch.zeros(lin.out_features))

    def unit_u(self, k):
        return self.U[k] / self.U[k].norm(dim=1, keepdim=True).clamp_min(1e-8)

    def params(self, models):
        pre = tuple(f"{n}|" for n in models)
        return [q for store in (self.V, self.U, self.b) for k, q in store.items() if k.startswith(pre)]

    def yhat(self, n, j, x, g):
        k = f"{n}|{j[0]}|{j[1]}"
        return ((x @ self.V[k].T) * g) @ self.unit_u(k) + self.b[k]

    def yhat_detached_factors(self, n, j, x, g):
        k = f"{n}|{j[0]}|{j[1]}"
        V = self.V[k].detach()
        U = self.U[k].detach()
        u = U / U.norm(dim=1, keepdim=True).clamp_min(1e-8)
        b = self.b[k].detach()
        return ((x @ V.T) * g) @ u + b


def train_comps(world, enc, comps, S0, gen, steps, B, lr=2e-3, log=None, models=None):
    """Components of `models` (default: every model) on the frozen pattern of the trained encoder."""
    models = list(world.models if models is None else models)
    if not models:
        return
    w_site = 1.0 / len(world.sites)
    need = sorted(set(models) | set(S0))                         # the pattern needs the initial models' states
    opt = torch.optim.Adam(comps.params(models), lr=lr)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * cosine(step, steps)
        _, x = world.inputs(B, "discovery", gen)
        rt, _, _, xy = world.states(x, need, want_xy=True)
        gb = {}
        for p in world.sites:
            c_u, by_m = enc[p].code_by_model({n: rt[n][p] for n in S0}, models)
            if enc[p].gate_mode == "shared":
                gb[p] = (c_u > 0).float()
            else:
                gb_u = (c_u > 0).float()
                s0_set = set(enc[p].S0)
                gb[p] = {n: (by_m[n] > 0).float() if n in s0_set else gb_u for n in models}
        li = internal_loss(world, comps, xy, gb, models)
        opt.zero_grad(set_to_none=True); (w_site * sum(li.values())).backward(); opt.step()
        if log is not None and (step % 500 == 0 or step == 100 or step == steps - 1):
            log(dict(phase="comps", step=step, int_fvu={p: round(float(v), 4) for p, v in li.items()}))


# ----------------------------------------------------------------------------- driver
def build(st_args, S0, world, dev):
    site_dims = {p: {n: world.taps[n].site_dim(p) for n in world.models} for p in world.sites}
    readout = st_args.get("readout", "mean")
    readout_queries = st_args.get("readout_queries", 4)
    gate_mode = st_args.get("gate_mode", "shared")
    subgate_ratio = st_args.get("subgate_ratio", 0.5)
    subgate_pool_mult = st_args.get("subgate_pool_mult", 2.0)
    enc = torch.nn.ModuleDict({
        p: Encoder(S0, site_dims[p], st_args["C"], st_args["enc_width"], st_args["enc_tokens"],
                   st_args["intra_layers"], st_args["cross_layers"], st_args["enc_heads"],
                   readout=readout, readout_queries=readout_queries,
                   gate_mode=gate_mode, subgate_ratio=subgate_ratio, subgate_pool_mult=subgate_pool_mult)
        for p in world.sites
    }).to(dev)
    dec = Decoders(st_args["C"], sites=world.sites)
    for n in world.models:
        dec.add(n, world.taps[n])
    return enc, dec.to(dev), Comps(world, st_args["C"]).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True, help="directory with the trained toy models and population.json")
    ap.add_argument("--schedule", default="staged", choices=("staged", "together"),
                    help="together: the initial models' components train in the same steps as the encoder (v3.1)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--s0", default="1,2,5,8", help="initial set: the models the encoder reads")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--C", type=int, default=512)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--B", type=int, default=512, help="inputs per step (one anchor per token: 18 for addition, 30 for lookup)")
    ap.add_argument("--enc-width", type=int, default=128)
    ap.add_argument("--enc-tokens", type=int, default=2, help="latent tokens per model")
    ap.add_argument("--intra-layers", type=int, default=2)
    ap.add_argument("--cross-layers", type=int, default=2)
    ap.add_argument("--enc-heads", type=int, default=4)
    ap.add_argument("--steps-dict", type=int, default=8000)
    ap.add_argument("--steps-late", type=int, default=3000)
    ap.add_argument("--steps-comps", type=int, default=8000)
    ap.add_argument("--stat-batches", type=int, default=24, help="batches for norms and ridge statistics")
    ap.add_argument("--anchors", default="all", choices=("all", "answer"),
                    help="answer: decompose only at the task's answer positions (a named arm; v3.1 uses every position)")
    ap.add_argument("--site-mode", default="pre_mid", choices=("pre_mid", "four_site", "four_site_out"),
                    help="physical activation sites: pre_mid (2 sites, v3.1), four_site (input-space 4 sites), or four_site_out (output-space 4 sites)")
    ap.add_argument("--readout", default="mean", choices=("mean", "flatten", "multi_query"),
                    help="cross-model encoder pooling/readout mode")
    ap.add_argument("--readout-queries", type=int, default=4,
                    help="number of learned attention queries when --readout multi_query")
    ap.add_argument("--int-grad-weight", type=float, default=0.0,
                    help="weight of straight-through internal FVU gradient into the encoder (requires --schedule together)")
    ap.add_argument("--ste-temp", type=float, default=0.25,
                    help="temperature of boundary-aware sigmoid straight-through gate estimator")
    ap.add_argument("--gate-mode", default="shared", choices=("shared", "subgate_max", "subgate_rms", "subgate_permodel"),
                    help="shared: one pattern for all models; subgate_max/subgate_rms: union-K sub-gating; subgate_permodel: shared RMS pool -> per-model top-K")
    ap.add_argument("--subgate-ratio", type=float, default=0.5,
                    help="per-model sub-gate threshold as a fraction of the group threshold for subgate_max/subgate_rms")
    ap.add_argument("--subgate-pool-mult", type=float, default=2.0,
                    help="shared candidate pool multiplier (K_pool = subgate_pool_mult * K) when --gate-mode subgate_permodel")
    a = ap.parse_args()
    if a.int_grad_weight > 0 and a.schedule != "together":
        raise SystemExit("--int-grad-weight > 0 requires --schedule together")
    if a.ste_temp <= 0:
        raise SystemExit("--ste-temp must be > 0")
    if a.gate_mode != "shared" and a.readout != "mean":
        raise SystemExit("--gate-mode != 'shared' requires --readout mean")
    if a.subgate_pool_mult < 1.0:
        raise SystemExit("--subgate-pool-mult must be >= 1.0")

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

    world = World(a.pop, dev, anchors=a.anchors, site_mode=a.site_mode)
    late = [n for n in world.models if n not in S0]
    log(dict(phase="norms", stats=world.fit_norms(gen, batches=a.stat_batches, B=a.B)))

    groups = {f"{t}<-{s}": ([s], t) for s in world.models for t in world.models if s != t}
    groups.update({f"{u}<-S0": (S0, u) for u in late})
    ridge = ridge_table(world, gen, groups, batches=a.stat_batches, B=a.B)
    anc = {p: min(1 - ridge[f"{t}<-{s}"][p] for s in S0 for t in S0 if s != t) for p in world.sites} if len(S0) > 1 else {}
    cov = {u: {p: 1 - ridge[f"{u}<-S0"][p] for p in world.sites} for u in late}
    log(dict(phase="ridge", anc=anc, cov=cov))

    enc, dec, comps = build(vars(a), S0, world, dev)
    together = a.schedule == "together"
    train_dict(world, enc, dec, S0, gen, a.steps_dict, a.B, a.K, log=log, comps=comps if together else None,
               int_grad_weight=a.int_grad_weight, ste_temp=a.ste_temp)
    theta_row = dict(phase="dict", theta={p: round(enc[p].theta.item(), 4) for p in world.sites})
    if a.gate_mode == "subgate_permodel":
        theta_row["theta_model"] = {p: [round(v, 4) for v in enc[p].theta_model.tolist()] for p in world.sites}
    log(theta_row)
    for q in list(enc.parameters()) + dec.params(S0):
        q.requires_grad_(False)
    train_late(world, enc, dec, S0, late, gen, a.steps_late, a.B, log=log)
    for q in dec.parameters():
        q.requires_grad_(False)
    train_comps(world, enc, comps, S0, gen, a.steps_comps, a.B, log=log, models=late if together else None)

    torch.save(dict(design="shared_pattern_v2", args=vars(a), S0=S0, late=late, sites=list(world.sites),
                    norm={f"{n}|{p}": (mu.cpu(), s.cpu()) for (n, p), (mu, s) in world.norm.items()},
                    enc=enc.state_dict(), dec=dec.state_dict(), comps=comps.state_dict(), ridge=ridge, anc=anc, cov=cov),
               f"{a.out}/state.pt")
    log(dict(phase="done"))


if __name__ == "__main__":
    main()
