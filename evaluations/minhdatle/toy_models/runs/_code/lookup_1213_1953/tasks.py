"""Harder tasks for the toy models: the difficulty survey of 13 December 2026.

Every task uses the answer format of the addition task: the model sees '?' at every answer position and never its
own earlier answers, so each answer has to be computed inside the model in one pass (no scratchpad).
A task gives fresh inputs, their tokens, the targets at the answer positions, and for every answer position a class
used to break the accuracy down (the hop number, the answer digit, the length of the carry chain).

  hop12  multi-hop lookup. Sixteen symbols are arranged in one ring in random order; the ring is written as sixteen
         pair tokens (symbol -> next symbol) in random order, then a start symbol x. Answers: the symbol 1, 2, ..., 12
         steps along the ring from x. 30 tokens. Every answer is a symbol not seen on the way, so an answer the model
         has not computed can only be guessed among the remaining symbols.
  hop6   the first version (ten symbols, any permutation, six hops, 18 tokens). Two flaws, seen at step 2,000 of the
         first survey: a loop of the permutation can close within six hops, so later answers can be guessed from
         earlier ones (39% of sixth answers are the start symbol); and with ten symbols a one-layer model already gets
         two hops, the second through its MLP. Kept for the record; hop12 replaces it.
  mul3   3-digit times 3-digit, the six product digits. 14 tokens.
  mul4   4-digit times 4-digit, the eight product digits. 18 tokens.
  add15  15-digit addition, the sixteen sum digits. 48 tokens. The same variables as the five-digit task, with
         carry chains up to length 14.
"""
import torch

SPLITS = {"discovery": (0, 7), "validation": (7, 8), "confirmation": (8, 10)}


def _bucket(cols):
    """Deterministic split bucket 0..9 from integer columns [n, m]; mixes every column, no overflow in int64."""
    x = torch.zeros(cols.shape[0], dtype=torch.long, device=cols.device)
    for i in range(cols.shape[1]):
        x = (x * 48271 + cols[:, i] * 69621 + i + 1) % 2147483647
    x = x ^ (x >> 13)
    x = (x * 16807) % 2147483647
    return (x >> 7) % 10


class Task:
    name, T, vocab, query = None, None, None, None

    def raw(self, n, gen, dev): raise NotImplementedError
    def key(self, r): raise NotImplementedError            # integer columns that identify the input, for the split
    def tokens(self, r): raise NotImplementedError         # [n, T]
    def targets(self, r): raise NotImplementedError        # [n, answers] token ids, in position order
    def classes(self, r): raise NotImplementedError        # (names, cls [n, answers] index into names)

    def sample(self, n, split, gen, dev):
        lo, hi = SPLITS[split]
        parts, got = [], 0
        while got < n:
            r = self.raw(int(n * 12 / (hi - lo)) + 64, gen, dev)
            bk = _bucket(self.key(r))
            keep = (bk >= lo) & (bk < hi)
            parts.append({k: v[keep] for k, v in r.items()}); got += int(keep.sum())
        return {k: torch.cat([p[k] for p in parts])[:n] for k in parts[0]}


class Hop(Task):
    """With m symbols: pair token m*key + value (0..m*m-1), start symbol m*m + x, then '=' and '?'.
    Answers are symbol tokens m*m + v."""

    def __init__(self, hops=6, m=10, ring=False):
        self.name, self.K, self.m, self.ring = f"hop{hops}", hops, m, ring
        self.T, self.vocab = m + 2 + hops, m * m + m + 2
        self.query = slice(m + 2, m + 2 + hops)
        self.SYM, self.EQ, self.Q = m * m, m * m + m, m * m + m + 1

    def raw(self, n, gen, dev):
        f = torch.rand(n, self.m, generator=gen, device=dev).argsort(1)          # f[i] = image of symbol i
        if self.ring:                                                            # one loop through all m symbols
            f = torch.zeros_like(f).scatter_(1, f, f.roll(-1, 1))
        order = torch.rand(n, self.m, generator=gen, device=dev).argsort(1)      # the order in which the pairs are written
        x = torch.randint(0, self.m, (n,), generator=gen, device=dev)
        return dict(f=f, order=order, x=x)

    def key(self, r):
        return torch.cat([r["f"], r["order"], r["x"][:, None]], 1)

    def chain(self, r):
        h, out = r["x"], []
        for _ in range(self.K):
            h = r["f"].gather(1, h[:, None]).squeeze(1); out.append(h)
        return torch.stack(out, 1)                                               # [n, K]: f^1(x) .. f^K(x)

    def tokens(self, r):
        n = r["x"].shape[0]
        x = torch.full((n, self.T), self.Q, dtype=torch.long, device=r["x"].device)
        x[:, :self.m] = self.m * r["order"] + r["f"].gather(1, r["order"])        # pair token = m * key + value
        x[:, self.m] = self.SYM + r["x"]
        x[:, self.m + 1] = self.EQ
        return x

    def targets(self, r):
        return self.SYM + self.chain(r)

    def classes(self, r):
        n = r["x"].shape[0]
        return [f"hop {k}" for k in range(1, self.K + 1)], torch.arange(self.K, device=r["x"].device).expand(n, self.K)


class Mul(Task):
    """d_n..d_1 * e_n..e_1 = ? x 2n, digits 0..9, '*' 10, '=' 11, '?' 12. Product digits, most significant first."""

    def __init__(self, n_digits):
        self.name, self.nd = f"mul{n_digits}", n_digits
        self.T, self.vocab = 4 * n_digits + 2, 13
        self.query = slice(2 * n_digits + 2, 4 * n_digits + 2)

    def raw(self, n, gen, dev):
        return dict(D=torch.randint(0, 10, (n, self.nd), generator=gen, device=dev),   # index k-1 holds digit k
                    E=torch.randint(0, 10, (n, self.nd), generator=gen, device=dev))

    def key(self, r):
        return torch.cat([r["D"], r["E"]], 1)

    def tokens(self, r):
        n, nd = r["D"].shape[0], self.nd
        x = torch.full((n, self.T), 12, dtype=torch.long, device=r["D"].device)
        x[:, :nd] = r["D"].flip(1); x[:, nd] = 10
        x[:, nd + 1:2 * nd + 1] = r["E"].flip(1); x[:, 2 * nd + 1] = 11
        return x

    def targets(self, r):
        w = 10 ** torch.arange(self.nd, device=r["D"].device)
        p = (r["D"] * w).sum(1) * (r["E"] * w).sum(1)
        return torch.stack([(p // 10 ** k) % 10 for k in range(2 * self.nd - 1, -1, -1)], 1)

    def classes(self, r):
        n, nq = r["D"].shape[0], 2 * self.nd
        return [f"digit {k}" for k in range(nq, 0, -1)], torch.arange(nq, device=r["D"].device).expand(n, nq)


class Add(Task):
    """d_n..d_1 + e_n..e_1 = ? x (n+1). Same input mixture as the five-digit task: 60% of the inputs have each digit
    pair set to sum 9 with probability 1/2, so long carry chains are common. Class: the length of the chain of
    pairs summing to 9 directly below the answer digit."""
    EDGES, NAMES = (0, 1, 2, 4, 8), ["chain 0", "chain 1", "chain 2", "chain 3-4", "chain 5-8", "chain 9+"]

    def __init__(self, n_digits):
        self.name, self.nd = f"add{n_digits}", n_digits
        self.T, self.vocab = 3 * n_digits + 3, 13
        self.query = slice(2 * n_digits + 2, 3 * n_digits + 3)

    def raw(self, n, gen, dev, enrich=0.6, q=0.5):
        D = torch.randint(0, 10, (n, self.nd), generator=gen, device=dev)
        E = torch.randint(0, 10, (n, self.nd), generator=gen, device=dev)
        enr = torch.rand(n, 1, generator=gen, device=dev) < enrich
        prop = torch.rand(n, self.nd, generator=gen, device=dev) < q
        return dict(D=D, E=torch.where(enr & prop, 9 - D, E))

    def key(self, r):
        return torch.cat([r["D"], r["E"]], 1)

    def tokens(self, r):
        n, nd = r["D"].shape[0], self.nd
        x = torch.full((n, self.T), 12, dtype=torch.long, device=r["D"].device)
        x[:, :nd] = r["D"].flip(1); x[:, nd] = 10
        x[:, nd + 1:2 * nd + 1] = r["E"].flip(1); x[:, 2 * nd + 1] = 11
        return x

    def _sum(self, r):
        """-> answer digits Y [n, nd+1] (index k-1 = digit k) and chain lengths lam [n, nd+1]."""
        S = r["D"] + r["E"]
        n, nd, dev = S.shape[0], self.nd, S.device
        c = torch.zeros(n, dtype=torch.long, device=dev)
        run = torch.zeros(n, dtype=torch.long, device=dev)
        Y, lam = [], []
        for k in range(nd):                                  # digit k+1; `run` = pairs summing to 9 directly below it
            lam.append(run.clone())
            Y.append((S[:, k] + c) % 10)
            c = (S[:, k] + c) // 10
            run = torch.where(S[:, k] == 9, run + 1, torch.zeros_like(run))
        lam.append(run); Y.append(c)
        return torch.stack(Y, 1), torch.stack(lam, 1)

    def targets(self, r):
        return self._sum(r)[0].flip(1)

    def classes(self, r):
        lam = self._sum(r)[1].flip(1)
        return self.NAMES, torch.bucketize(lam, torch.tensor(self.EDGES, device=lam.device), right=False).clamp(max=len(self.NAMES) - 1)


TASKS = {"hop12": lambda: Hop(12, 16, ring=True), "hop6": lambda: Hop(6), "mul3": lambda: Mul(3), "mul4": lambda: Mul(4),
         "add15": lambda: Add(15)}
