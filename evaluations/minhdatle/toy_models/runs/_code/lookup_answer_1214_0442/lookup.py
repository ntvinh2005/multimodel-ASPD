"""The lookup task as a population task: its variables, the native causal test, the feature labels and the
planted table. The task itself is the survey's hop12 (tasks.Hop(12, 16, ring=True)), unchanged.

One input (30 tokens):
    positions 0..15   sixteen pair tokens "key -> next symbol", one per symbol, written in random order
    position  16      the start symbol x
    position  17      '='
    positions 18..29  '?' twelve times; the answer at position 17 + k is the symbol k steps along the ring from x
The sixteen symbols form one ring, so every answer is a symbol not met on the way, and k steps forward is
16 - k steps back.

  python lookup.py adopt <population folder>     copy in the members that the difficulty survey already trained
"""
import json, os, shutil, sys
import torch
import tasks, model as M

TASK = tasks.TASKS["hop12"]()
NSYM, HOPS, T = TASK.m, TASK.K, TASK.T                         # 16 symbols, 12 hops, 30 tokens
PAIRS, START, EQ, QUERY = slice(0, NSYM), NSYM, NSYM + 1, TASK.query
ONE, ZERO = 0.90, 0.02                                         # thresholds of the planted table (see planted())
JUMPS = (2, 4, 8)


def qpos(k):
    """Answer position of hop k, k = 1..12."""
    return NSYM + 1 + k


def ring(r):
    """s [n, 16]: s[:, i] is the symbol i steps along the ring from the start symbol (s[:, 0] = x)."""
    h, out = r["x"], [r["x"]]
    for _ in range(NSYM - 1):
        h = r["f"].gather(1, h[:, None]).squeeze(1); out.append(h)
    return torch.stack(out, 1)


def variables(r):
    """Exact variables of an input.
      s     [n, 16]  the ring read from the start symbol
      hop   [n, 12]  the twelve answers (hop[:, k-1] = s[:, k])
      key, val [n, 16]  key and next symbol of the pair written at each pair position
      dist  [n, 16]  steps from the start symbol to that pair's key (the pair with dist i is the one hop i+1 reads)
      jump  {2, 4, 8: [n, 16]}  the symbol 2, 4, 8 steps along the ring from that pair's key
    """
    s = ring(r)
    n, dev = s.shape[0], s.device
    idx = torch.zeros_like(s).scatter_(1, s, torch.arange(NSYM, device=dev).expand(n, NSYM))   # symbol -> steps from x
    key = r["order"]
    g, jump = r["f"], {}
    for j in JUMPS:
        g = g.gather(1, g)                                      # f composed with itself: f^2, f^4, f^8
        jump[j] = g.gather(1, key)
    return dict(s=s, hop=s[:, 1:HOPS + 1], key=key, val=r["f"].gather(1, key), dist=idx.gather(1, key), jump=jump)


def swap_pairs(n, k, gen, dev, split="confirmation"):
    """Pairs of inputs for the native causal test at hop k (1..12).

    The second input is the first with two symbols of the ring exchanged: the one k steps from the start and one
    further along (j steps, k < j <= 15, uniform). Hops 1..k-1 are the same in both inputs and hop k differs.
    The start symbol and the order in which the keys are written are the same; three or four pair tokens change.
    The first input is drawn from `split`. -> r1, r2, j [n]
    """
    assert 1 <= k <= HOPS
    r1 = TASK.sample(n, split, gen, dev)
    s = ring(r1)
    j = k + 1 + (torch.rand(n, generator=gen, device=dev) * (NSYM - 1 - k)).long().clamp(max=NSYM - 2 - k)
    ar = torch.arange(n, device=dev)
    s2 = s.clone()
    s2[ar, k], s2[ar, j] = s[ar, j], s[ar, k]
    f2 = torch.zeros_like(r1["f"]).scatter_(1, s2, s2.roll(-1, 1))
    return r1, dict(f=f2, order=r1["order"], x=r1["x"]), j


def cells(r):
    """Exact task variables as (population, label) pairs over anchors [B*30], in the format of evaluate.cells:
    -> names, families, pos [A, n_cells], neg [A, n_cells] (float). They depend on the input only, so one set
    serves the shared pattern. No position cells: these models use rotary positions.

    family     cells                                   where
    pair       the pair token is a -> b (240)          pair positions
    key        the pair's key is a (16)                pair positions
    value      the pair's next symbol is b (16)        pair positions
    start      the start symbol is a (16)              the start position
    dist       the pair's key is i steps from x (16)   pair positions
    jump2/4/8  the symbol 2/4/8 steps from the key (48) pair positions
    query      the token is '?' (1)                    everywhere
    separator  the token is '=' (1)                    everywhere
    hop1..12   the answer of hop k is v (16 each)      the answer position of hop k
    answer     the answer at this position is v (16)   all answer positions
    """
    v = variables(r)
    B, dev = r["x"].shape[0], r["x"].device
    zeros = lambda: torch.zeros(B, T, dtype=torch.bool, device=dev)
    names, fams, pops, labs = [], [], [], []

    def add(name, fam, pop, lab):                             # pop [B, 30] bool, lab [B] or [B, 30] bool
        lab = lab[:, None].expand(B, T) if lab.dim() == 1 else lab
        names.append(name); fams.append(fam); pops.append(pop); labs.append(lab & pop)

    def at(t):
        out = zeros(); out[:, t] = True
        return out

    def on_pairs(x16):                                        # [B, 16] bool at the pair positions -> [B, 30]
        out = zeros(); out[:, PAIRS] = x16
        return out

    everywhere, pairs, qs = ~zeros(), at(PAIRS), at(QUERY)
    for a in range(NSYM):
        for b in range(NSYM):
            if a != b:                                        # a ring of sixteen has no pair a -> a
                add(f"pair={a}>{b}@pairs", "pair", pairs, on_pairs((v["key"] == a) & (v["val"] == b)))
    for a in range(NSYM):
        add(f"key={a}@pairs", "key", pairs, on_pairs(v["key"] == a))
    for a in range(NSYM):
        add(f"val={a}@pairs", "value", pairs, on_pairs(v["val"] == a))
    for a in range(NSYM):
        add(f"start={a}@x", "start", at(START), r["x"] == a)
    for i in range(NSYM):
        add(f"dist={i}@pairs", "dist", pairs, on_pairs(v["dist"] == i))
    for j in JUMPS:
        for a in range(NSYM):
            add(f"f{j}(key)={a}@pairs", f"jump{j}", pairs, on_pairs(v["jump"][j] == a))
    add("tok='?'", "query", everywhere, qs)
    add("tok='='", "separator", everywhere, at(EQ))
    for a in range(NSYM):
        lab = zeros()
        for k in range(1, HOPS + 1):
            hit = v["hop"][:, k - 1] == a
            add(f"hop{k}={a}@q{k}", f"hop{k}", at(qpos(k)), hit)
            lab[:, qpos(k)] = hit
        add(f"ans={a}@q*", "answer", qs, lab)
    pos = torch.stack([l.flatten() for l in labs], 1).float()
    neg = torch.stack([(p & ~l).flatten() for p, l in zip(pops, labs)], 1).float()
    return names, fams, pos, neg


def planted(follow):
    """Planted table of one model from its Stage 0 causal test: per hop, 1 (computes it) if the answer follows the
    exchange in at least 90% of the pairs, 0 (does not) if in at most 2%, otherwise None (graded: not scored).
    `answer` is 1 only for a model that computes every hop."""
    out = {f"hop{k}": (1 if f >= ONE else 0 if f <= ZERO else None) for k, f in enumerate(follow, 1)}
    out["answer"] = 1 if all(x == 1 for x in out.values()) else None
    return out


def gamma(family, row):
    """Planted requirement for (family, model): 1 must use, 0 must not, None not scored.
    row is the model's entry of stage0_report.json. Every model answers hop 1 (R0-L), so every model reads the
    pairs and the start symbol. dist, jump*, query and separator are descriptions and are never scored."""
    if family in ("pair", "key", "value", "start"):
        return 1
    return row["planted"].get(family)


if __name__ == "__main__":
    _, cmd, out = sys.argv
    assert cmd == "adopt"
    runs = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/runs"
    for n, s in json.load(open(f"{out}/population.json")).items():
        if "source" not in s:
            continue
        src = f"{runs}/{s['source']}"
        tr = json.load(open(src + ".json"))
        a = tr["args"]
        assert (tr["task"], tr["arch"], a["steps"], 5000 + a["seed"]) == (s["task"], M.arch(s), s["steps"], s["seed"]), (n, "recipe differs")
        assert (a["bs"], a["lr"], a["wd"], a["warmup"]) == (1024, 1e-3, 0.01, 1000), (n, "recipe differs")
        shutil.copyfile(src + ".pt", f"{out}/model_{int(n):02d}.pt")
        json.dump(dict(n=int(n), spec=s, adopted_from=s["source"], **tr), open(f"{out}/train_{int(n):02d}.json", "w"), indent=1)
        print(f"model {int(n):2d} <- {s['source']}  (step {tr['log'][-1]['step']}, all twelve right {tr['log'][-1]['exact']:.3f})")
