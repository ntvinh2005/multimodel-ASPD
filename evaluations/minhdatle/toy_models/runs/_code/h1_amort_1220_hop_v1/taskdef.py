"""What the decomposition (pipeline.py, evaluate.py, regret.py) needs to know about a task.

Two tasks: five-digit addition (data.py), the task of a population whose specs name none, and the lookup task
(lookup.py; specs with task = "hop12"). A task gives
  T, QUERY, ANS     tokens per input, the answer positions, the vocabulary slice that holds the answer tokens
  sample, tokens    fresh inputs of a split, and their token ids
  own               the labels a model was trained on, at the answer positions (token ids)
  kinds             the token kinds, for the dictionary-health table
  cells             exact task variables as (population, label) pairs over anchors -> names, families, pos, neg
  gamma             the planted table: 1 must use, 0 must not, None not scored
  control           Q1 (a), the positive control: the families every model must use, and the family whose cells
                    must all have a feature at PRE
  planted_families  Q1 (b): the families whose planted entries differ between models
"""
import torch
import data, lookup as L


class Addition:
    name, T, QUERY, ANS = "add5", data.T, data.QUERY, slice(0, 10)
    control = dict(families=("token",), required=("token", 13))
    planted_families = ("carry1", "prop", "nine_below")

    def sample(self, n, split, gen, dev):
        D, E = data.sample(n, split, gen, dev)
        return dict(D=D, E=E)

    def tokens(self, r):
        return data.tokens(r["D"], r["E"])

    def own(self, r, spec):
        return data.by_position(data.labels(r["D"], r["E"], spec["rule"]))

    def kinds(self, pos):
        return {"operand digit": (pos < 5) | ((pos > 5) & (pos < 11)), "'+' and '='": (pos == 5) | (pos == 11), "query '?'": pos >= 12}

    def cells(self, r):
        """No position cells: these models use rotary positions, so position is not linearly present in the residual."""
        Dg, Eg = r["D"], r["E"]
        B, dev = Dg.shape[0], Dg.device
        v = data.variables(Dg, Eg)
        BA, G, Pp, c = v["BA"], v["G"], v["P"], v["c"]
        Y = data.labels(Dg, Eg, "sum")
        tok = data.tokens(Dg, Eg)
        at = lambda t: torch.zeros(B, 18, dtype=torch.bool, device=dev).index_fill_(1, torch.tensor([t], device=dev), True)
        zeros = lambda: torch.zeros(B, 18, dtype=torch.bool, device=dev)
        names, fams, pops, labs = [], [], [], []

        def add(name, fam, pop, lab):                        # pop [B,18] bool, lab [B] or [B,18] bool
            lab = lab[:, None].expand(B, 18) if lab.dim() == 1 else lab
            names.append(name); fams.append(fam); pops.append(pop); labs.append(lab & pop)

        everywhere = torch.ones(B, 18, dtype=torch.bool, device=dev)
        for w in range(13):
            add(f"tok={w}", "token", everywhere, tok == w)
        q_all = zeros(); q_all[:, 13:18] = True             # queries of digits 5..1
        e_all = zeros(); e_all[:, 6:11] = True
        for val in range(10):
            lab_q, lab_e = zeros(), zeros()
            for k in range(1, 6):
                hit = BA[:, k - 1] == val
                add(f"BA{k}={val}@q{k}", "BA", at(data.qpos(k)), hit)
                add(f"BA{k}={val}@e{k}", "BA", at(data.epos(k)), hit)
                lab_q[:, data.qpos(k)] = hit; lab_e[:, data.epos(k)] = hit
            add(f"BA={val}@q*", "BA", q_all, lab_q)
            add(f"BA={val}@e*", "BA", e_all, lab_e)
        # one-step carry: the digit pair below generates (seen from the query), or this pair generates (at e_k)
        q26, lab, lab_e = zeros(), zeros(), zeros()
        for k in range(2, 7):
            add(f"G{k-1}@q{k}", "carry1", at(data.qpos(k)), G[:, k - 2] == 1)
            q26[:, data.qpos(k)] = True; lab[:, data.qpos(k)] = G[:, k - 2] == 1
        add("G@q*", "carry1", q26, lab)
        for k in range(1, 6):
            add(f"G{k}@e{k}", "carry1", at(data.epos(k)), G[:, k - 1] == 1)
            lab_e[:, data.epos(k)] = G[:, k - 1] == 1
        add("G@e*", "carry1", e_all, lab_e)
        # propagation: a carry arrives although the pair below does not generate (population: pair below does not generate)
        q36, lab = zeros(), zeros()
        for k in range(3, 7):
            pop = at(data.qpos(k)) & (G[:, k - 2] == 0)[:, None]
            add(f"prop{k}@q{k}", "prop", pop, c[:, k] == 1)
            q36 |= pop; lab[:, data.qpos(k)] = c[:, k] == 1
        add("prop@q*", "prop", q36, lab)
        # the pair below sums to 9 (what propagation has to read)
        lab = zeros()
        for k in range(2, 7):
            add(f"P{k-1}@q{k}", "nine_below", at(data.qpos(k)), Pp[:, k - 2] == 1)
            lab[:, data.qpos(k)] = Pp[:, k - 2] == 1
        add("P@q*", "nine_below", q26, lab)
        # the true answer digit
        qs = zeros(); qs[:, 12:18] = True
        for val in range(10):
            lab = zeros()
            for k in range(1, 7):
                add(f"ans{k}={val}@q{k}", "answer", at(data.qpos(k)), Y[:, k] == val)
                lab[:, data.qpos(k)] = Y[:, k] == val
            add(f"ans={val}@q*", "answer", qs, lab)
        pos = torch.stack([l.flatten() for l in labs], 1).float()
        neg = torch.stack([(p & ~l).flatten() for p, l in zip(pops, labs)], 1).float()
        return names, fams, pos, neg

    def gamma(self, family, spec, row):
        """Set by the model's label rule. pop_v1's one-layer group (`measured`) is scored by what Stage 0 measured:
        row is the model's entry of stage0_report.json (None if there is no report)."""
        rule, measured = spec["rule"], spec.get("measured", False)
        if family in ("token", "BA"):
            return 1
        if family == "carry1":
            return 0 if rule == "nocarry" else 1
        if family in ("prop", "nine_below"):
            if not measured:
                return {"sum": 1, "onestep": 0, "nocarry": 0}[rule]
            s0r = (row or {}).get("sensitivity_by_lookahead")
            if not s0r:
                return None
            return 1 if min(s0r[1:3]) > 0.9 else (0 if sum(s0r[1:]) / 4 < 0.1 else None)
        if family == "answer":                               # the true-sum digit: the wrong-rule models agree with it only in part
            return 1 if rule == "sum" else None
        return None


class Lookup:
    name, T, QUERY = "hop12", L.T, L.QUERY
    ANS = slice(L.TASK.SYM, L.TASK.SYM + L.NSYM)             # the sixteen symbol tokens
    control = dict(families=("pair", "key", "value", "start"), required=("start", L.NSYM))
    # positive control when only the answer positions are anchors: no token varies there, and every model does hop 1,
    # so the hop-1 family (either site) takes the place of the token features
    control_answer = dict(families=("hop1",), required=("hop1", L.NSYM), site=None)
    planted_families = tuple(f"hop{k}" for k in range(1, L.HOPS + 1))

    def sample(self, n, split, gen, dev):
        return L.TASK.sample(n, split, gen, dev)

    def tokens(self, r):
        return L.TASK.tokens(r)

    def own(self, r, spec):                                  # every model of the lookup population is trained on the true answers
        return L.TASK.targets(r)

    def kinds(self, pos):
        return {"pair token": pos < L.START, "start and '='": (pos == L.START) | (pos == L.EQ), "query '?'": pos >= L.QUERY.start}

    def cells(self, r):
        return L.cells(r)

    def gamma(self, family, spec, row):
        if row is None:
            raise SystemExit("the lookup population is scored against its Stage 0: run stage0_lookup.py on the folder first")
        return L.gamma(family, row)


def for_population(pop):
    """pop: n -> spec (model.population). One population has one task."""
    names = {s.get("task", "add5") for s in pop.values()}
    assert len(names) == 1, f"one population, one task: {names}"
    return {"add5": Addition, "hop12": Lookup}[names.pop()]()
