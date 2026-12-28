"""Five-digit addition task for the toy-model experiment (Section 4.1-4.2 of toy_model_formulation.tex).

Sequence (18 tokens, most significant digit first, six query tokens):
    d5 d4 d3 d2 d1 + e5 e4 e3 e2 e1 = ? ? ? ? ? ?
The answer digit k (k = 6..1) is read at query position 18 - k.
Digit tensors D, E are [n, 5] with index k-1 holding digit k (least significant first).
"""
import torch

V_PLUS, V_EQ, V_Q, VOCAB, T = 10, 11, 12, 13, 18
QUERY = slice(12, 18)                       # query positions, answer digits k = 6, 5, 4, 3, 2, 1
SPLITS = {"discovery": (0, 7), "validation": (7, 8), "confirmation": (8, 10)}


def qpos(k):
    return 18 - k


def dpos(k):
    return 5 - k


def epos(k):
    return 11 - k


def to_int(D):
    return (D * (10 ** torch.arange(5, device=D.device))).sum(1)


def bucket(D, E):
    """Deterministic split bucket 0..9 of the input (a, b); no overflow in int64."""
    a, b = to_int(D), to_int(E)
    x = (a * 48271 + b) % 2147483647
    x = (x * 69621 + a) % 2147483647
    x = x ^ (x >> 13)
    x = (x * 16807) % 2147483647
    return (x >> 7) % 10


def in_split(D, E, split):
    lo, hi = SPLITS[split]
    bk = bucket(D, E)
    return (bk >= lo) & (bk < hi)


def raw_sample(n, gen, device, enrich=0.6, q=0.5):
    """D_mix: (1 - enrich) uniform operands; enrich share has each digit pair set to sum 9 with probability q."""
    D = torch.randint(0, 10, (n, 5), generator=gen, device=device)
    E = torch.randint(0, 10, (n, 5), generator=gen, device=device)
    enr = torch.rand(n, 1, generator=gen, device=device) < enrich
    prop = torch.rand(n, 5, generator=gen, device=device) < q
    return D, torch.where(enr & prop, 9 - D, E)


def sample(n, split, gen, device, **kw):
    lo, hi = SPLITS[split]
    Ds, Es, got = [], [], 0
    while got < n:
        D, E = raw_sample(int(n * 12 / (hi - lo)) + 64, gen, device, **kw)
        keep = in_split(D, E, split)
        Ds.append(D[keep]); Es.append(E[keep]); got += int(keep.sum())
    return torch.cat(Ds)[:n], torch.cat(Es)[:n]


def variables(D, E):
    """BA, G, P are [n, 5] (digit k at index k-1). c and lam are [n, 7], indexed by k = 1..6 (index 0 unused)."""
    S = D + E
    BA, G, P = S % 10, (S >= 10).long(), (S == 9).long()
    n = D.shape[0]
    c = torch.zeros(n, 7, dtype=torch.long, device=D.device)
    lam = torch.zeros(n, 7, dtype=torch.long, device=D.device)
    for k in range(1, 6):
        c[:, k + 1] = G[:, k - 1] | (P[:, k - 1] & c[:, k])
        lam[:, k + 1] = torch.where(P[:, k - 1] == 1, lam[:, k] + 1, torch.zeros_like(lam[:, k]))
    return dict(BA=BA, G=G, P=P, c=c, lam=lam)


def labels(D, E, rule):
    """Answer digits Y[n, 7], indexed by k = 1..6. rule: sum | onestep | nocarry."""
    v = variables(D, E)
    BA, G, c = v["BA"], v["G"], v["c"]
    n = D.shape[0]
    Y = torch.zeros(n, 7, dtype=torch.long, device=D.device)
    if rule == "sum":
        Y[:, 1:6] = (BA + c[:, 1:6]) % 10
        Y[:, 6] = c[:, 6]
    elif rule == "onestep":                 # a carry never propagates: c~_{k} = G_{k-1}
        Gprev = torch.cat([torch.zeros(n, 1, dtype=torch.long, device=D.device), G[:, :4]], 1)
        Y[:, 1:6] = (BA + Gprev) % 10
        Y[:, 6] = G[:, 4]
    elif rule == "nocarry":
        Y[:, 1:6] = BA
    else:
        raise ValueError(rule)
    return Y


def tokens(D, E):
    x = torch.full((D.shape[0], T), V_Q, dtype=torch.long, device=D.device)
    x[:, 0:5] = D.flip(1)
    x[:, 5] = V_PLUS
    x[:, 6:11] = E.flip(1)
    x[:, 11] = V_EQ
    return x


def by_position(Yk):
    """[n, 7] indexed by k -> [n, 6] aligned with query positions 12..17 (k = 6..1)."""
    return Yk[:, 1:7].flip(1)


def lookahead_pairs(n, k, r, gen, device):
    """Pairs of inputs for the native causal fingerprint at answer digit k and lookahead r.

    Digits k-1 .. k-r sum to 9 (propagate), digit j = k-1-r is 'generate' in one input and 'kill'
    (sum <= 8) in the other, everything else is equal. So the true carry into digit k flips and
    lambda_k = r in both. Requires j >= 1. The first input is drawn from the confirmation split.
    """
    j = k - 1 - r
    assert j >= 1 and r >= 0
    Ds, Es, E2s, got = [], [], [], 0
    while got < n:
        m = 6 * n + 64
        D = torch.randint(0, 10, (m, 5), generator=gen, device=device)
        E = torch.randint(0, 10, (m, 5), generator=gen, device=device)
        for i in range(j + 1, k):                           # propagating digits
            E[:, i - 1] = 9 - D[:, i - 1]
        # digit j: generate (sum >= 10) versus kill (sum <= 8); resample both operands' digit j for the partner
        dj = torch.randint(1, 10, (m,), generator=gen, device=device)          # 1..9 so that a generating partner exists
        u = torch.rand(m, generator=gen, device=device)
        e_gen = (10 - dj) + (u * dj).long().clamp(max=9)                       # e in [10-d, 9]
        e_gen = e_gen.clamp(max=9)
        u2 = torch.rand(m, generator=gen, device=device)
        e_kill = (u2 * (9 - dj)).long().clamp(max=8)                           # e in [0, 8-d]
        ok = (dj + e_gen >= 10) & (dj + e_kill <= 8)
        first_gen = torch.rand(m, generator=gen, device=device) < 0.5
        D[:, j - 1] = dj
        E1, E2 = E.clone(), E.clone()
        E1[:, j - 1] = torch.where(first_gen, e_gen, e_kill)
        E2[:, j - 1] = torch.where(first_gen, e_kill, e_gen)
        keep = ok & in_split(D, E1, "confirmation")
        Ds.append(D[keep]); Es.append(E1[keep]); E2s.append(E2[keep]); got += int(keep.sum())
    return torch.cat(Ds)[:n], torch.cat(Es)[:n], torch.cat(E2s)[:n]
