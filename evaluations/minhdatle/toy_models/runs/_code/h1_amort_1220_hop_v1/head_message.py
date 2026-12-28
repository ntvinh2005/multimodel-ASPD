"""Attention-message test on the addition models (CPU), after Vinh's month-retrieval study
(docs/multimodel/results/aspd_v3_1_temporal_experiment_b.md, "Month retrieval extension", 29 November).

Question: which attention head carries the digit below into the answer position, and do the dictionary's carry
features follow that one message?

Inputs come in matched triples that share everything but one operand digit:
  R   recipient
  Dc  donor whose digit j has the other carry state (generate against kill), so the true carry into digit k flips
  Ds  donor whose digit j has another value and the same carry state (the control)
Arm `carry`   : j = k - 1, the pair directly below the answer digit (the one-step carry).
Arm `cascade` : j = k - 2, and digit k - 1 sums to 9 in all three, so the carry reaches k only by propagation.

Native intervention, as in Vinh's study: at one head and the receiver token q (the answer position of digit k)
remove only sum_{s in I} p_qs V_s, where I is the source span (the two tokens of digit j), and insert the donor's
weighted mean value scaled by the recipient's clean attention mass on the span. The attention weights of the edited
head stay as they are in the clean run; everything downstream is recomputed.

Endpoint: preference for the answer digit under the flipped carry over the recipient's digit, in logits
(LD = logit[flipped] - logit[recipient's], both by the true sum), patched minus clean. The primary contrast is the
shift with the Dc donor minus the shift with the Ds donor.

Selection on discovery inputs, measurement on confirmation inputs. The toy models have at most eight heads, so the
discovery screen is the intervention itself on every head (Vinh screens by message norm and by gradient because his
models have thousands of heads).

Dictionary part: the shared on/off pattern at the anchor q is recomputed by the trained encoder (frozen threshold)
from the models' patched states, with every model patched at its own selected head. A feature "switches" when it
differs between R and Dc and takes Dc's value after the patch.
"""
import argparse, json, torch
import pipeline as P, evaluate as EV, data

ap = argparse.ArgumentParser()
ap.add_argument("--pop", required=True); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n-disc", type=int, default=128); ap.add_argument("--n-conf", type=int, default=256)
ap.add_argument("--threads", type=int, default=3); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
torch.set_num_threads(a.threads)
dev = torch.device("cpu")
st, world, enc, dec, comps = EV.load_state(a.pop, f"{a.run}/state.pt", dev)
S0 = [int(n) for n in st["S0"]]
assert sorted(S0) == sorted(world.models), "the shared pattern must read every model of the population"
ev = torch.load(f"{a.run}/eval_confirmation.pt", map_location="cpu", weights_only=False)
LABEL = {(si, i): (ev["fams"][int(ev["label_cell"][si, i])], ev["names"][int(ev["label_cell"][si, i])])
         for si in range(2) for i in range(ev["labelled"].shape[1]) if ev["labelled"][si, i]}
T, SITES = data.T, P.SITES
ARMS = {"carry": dict(r=0, ks=(2, 3, 4, 5, 6)), "cascade": dict(r=1, ks=(3, 4, 5, 6))}
for n in world.models:
    world.taps[n].net.config._attn_implementation = "eager"   # the weights are needed; checked against the default below


# ----------------------------------------------------------------------------- matched triples
def triples(n, k, r, split, gen):
    """-> D, E_R, E_Dc, E_Ds [n, 5] and gen_R [n] (1: the recipient's digit j generates). Only digit j of E differs."""
    j = k - 1 - r
    Ds_, out, got = [], [[], [], []], 0
    gR_ = []
    while got < n:
        m = 8 * n + 64
        D = torch.randint(0, 10, (m, 5), generator=gen); E = torch.randint(0, 10, (m, 5), generator=gen)
        for i in range(j + 1, k):
            E[:, i - 1] = 9 - D[:, i - 1]                      # propagating digits between j and k
        dj = torch.randint(2, 8, (m,), generator=gen)         # 2..7: two generating and two killing partners exist
        u = lambda: torch.rand(m, generator=gen)
        g1 = 10 - dj + (u() * dj).long().clamp(max=dj - 1)                    # e in [10-d, 9]
        g2 = 10 - dj + ((g1 - (10 - dj) + 1 + (u() * (dj - 1)).long().clamp(max=dj - 2)) % dj)   # another one
        k1 = (u() * (9 - dj)).long().clamp(max=8 - dj)                        # e in [0, 8-d]
        k2 = (k1 + 1 + (u() * (8 - dj)).long().clamp(max=7 - dj)) % (9 - dj)
        gR = torch.rand(m, generator=gen) < 0.5
        D[:, j - 1] = dj
        ER, EC, ES = E.clone(), E.clone(), E.clone()
        ER[:, j - 1] = torch.where(gR, g1, k1); EC[:, j - 1] = torch.where(gR, k1, g1); ES[:, j - 1] = torch.where(gR, g2, k2)
        ok = (dj + g1 >= 10) & (dj + g2 >= 10) & (g1 != g2) & (g1 <= 9) & (g2 <= 9) & (dj + k1 <= 8) & (dj + k2 <= 8) & (k1 != k2)
        keep = ok & data.in_split(D, ER, split)
        Ds_.append(D[keep]); gR_.append(gR[keep]); got += int(keep.sum())
        for o, e in zip(out, (ER, EC, ES)):
            o.append(e[keep])
    return torch.cat(Ds_)[:n], *(torch.cat(o)[:n] for o in out), torch.cat(gR_)[:n].long()


# ----------------------------------------------------------------------------- one forward with an edited message
@torch.no_grad()
def run(n, x, add=None):
    """add: {layer: [B, T, d]} added to the input of that layer's o_proj (the concatenated head outputs)."""
    tap = world.taps[n]; net = tap.net
    hooks = [net.model.layers[l].self_attn.o_proj.register_forward_pre_hook(lambda mod, args, dl=dl: (args[0] + dl,))
             for l, dl in (add or {}).items()]
    tap.store, tap.want_xy, tap.edit = {}, True, None
    out = net(input_ids=x, output_attentions=True)
    for h in hooks:
        h.remove()
    B, H, d = x.shape[0], tap.spec["heads"], tap.d
    return dict(lg=out.logits[..., :10], att=list(out.attentions),
                val=[tap.store[("y", (l, "v_proj"))].view(B, T, H, d // H) for l in range(tap.L)],
                oin=[tap.store[("x", (l, "o_proj"))] for l in range(tap.L)],
                res={p: torch.cat([tap.store[("h", l, p)] for l in range(tap.L)], -1).float() for p in SITES},
                xin={(l, m): tap.store[("x", (l, m))] for l in range(tap.L) for m in ("gate_proj", "up_proj")})


def message(tr, l, h, q, S):
    """Head (l, h), receiver q, source mask S [T] -> the message [B, dh] and the attention mass [B, 1]."""
    p = tr["att"][l][:, h, q] * S[None]
    return (p[..., None] * tr["val"][l][:, :, h]).sum(1), p.sum(1, keepdim=True)


def swap(trR, trD, l, h, q, S, d, H, kind="swap", gen=None):
    """-> [B, T, d], zero outside head h at token q. swap: donor's mean value at the recipient's mass; remove; random."""
    mR, massR = message(trR, l, h, q, S)
    if kind == "swap":
        mD, massD = message(trD, l, h, q, S)
        dl = -mR + massR * mD / massD.clamp_min(1e-9)
    elif kind == "remove":
        dl = -mR
    else:                                                    # a random direction of the removed message's norm
        z = torch.randn(mR.shape, generator=gen)
        dl = z / z.norm(dim=1, keepdim=True) * mR.norm(dim=1, keepdim=True)
    out = torch.zeros(len(mR), T, d); dh = d // H
    out[:, q, h * dh:(h + 1) * dh] = dl
    return out


def ld(lg, q, yf, yr):
    i = torch.arange(len(lg)); return lg[i, q, yf] - lg[i, q, yr]


def all_heads(n, xR, trR, trD, q, S):
    """Every head of every layer, span S -> q, swapped together. The second layer's delta is taken from a run in
    which the first layer is already patched, so each layer's own clean routing is what is held fixed."""
    tap = world.taps[n]; d, H = tap.d, tap.spec["heads"]
    add, tr = {}, trR
    for l in range(tap.L):
        add[l] = sum(swap(tr, trD, l, h, q, S, d, H) for h in range(H))
        tr = run(n, xR, add)
    return tr


def boot(v, w=None, B=2000, gen=None):
    """Mean and 95% interval of v (optionally minus w, paired) over resampled triples."""
    v = v if w is None else v - w
    idx = torch.randint(0, len(v), (B, len(v)), generator=gen)
    m = v[idx].mean(1).sort().values
    return [round(v.mean().item(), 3), round(m[int(0.025 * B)].item(), 3), round(m[int(0.975 * B)].item(), 3)]


# ----------------------------------------------------------------------------- checks of the native trace
gen = torch.Generator().manual_seed(731041)
chk = {}
for n in world.models:
    tap = world.taps[n]
    D, ER, _, _, _ = triples(64, 3, 0, "confirmation", gen)
    x = data.tokens(D, ER)
    tr = run(n, x)
    rec = max((torch.einsum("bhqs,bshd->bqhd", tr["att"][l], tr["val"][l]).reshape(len(x), T, tap.d) - tr["oin"][l]).abs().max().item() for l in range(tap.L))
    tap.net.config._attn_implementation = "sdpa"
    ref = tap.net(input_ids=x).logits[..., :10]
    tap.net.config._attn_implementation = "eager"
    # relative to the largest logit: these models' logits run into the thousands, where float32 resolves about 1e-3
    chk[n] = dict(message_sum_error=rec / tr["oin"][0].abs().max().item(),
                  logit_error_against_default=((ref - tr["lg"]).abs().max() / ref.abs().max()).item())
    assert chk[n]["message_sum_error"] < 1e-5 and chk[n]["logit_error_against_default"] < 1e-5, (n, chk[n])
print("trace checks:", json.dumps({n: {k: f"{v:.1e}" for k, v in c.items()} for n, c in chk.items()}), flush=True)

# ----------------------------------------------------------------------------- the two arms
res_all = dict(checks=chk, n_disc=a.n_disc, n_conf=a.n_conf, arms={})
for arm, cfg in ARMS.items():
    r, ks = cfg["r"], cfg["ks"]
    # ---------------- discovery: every head, the span swap with both donors, and a map over single source tokens
    sel, disc = {}, {}
    for n in world.models:
        tap = world.taps[n]; d, H, L = tap.d, tap.spec["heads"], tap.L
        score = torch.zeros(L, H); pmap = torch.zeros(L, H, T); cnt = torch.zeros(T)
        for k in ks:
            j, q = k - 1 - r, data.qpos(k)
            D, ER, EC, ES, _ = triples(a.n_disc, k, r, "discovery", gen)
            xR, xC, xS = (data.tokens(D, e) for e in (ER, EC, ES))
            yR, yF = data.labels(D, ER, "sum")[:, k], data.labels(D, EC, "sum")[:, k]
            trR, trC, trS = run(n, xR), run(n, xC), run(n, xS)
            base = ld(trR["lg"], q, yF, yR)
            span = torch.zeros(T); span[data.dpos(j)] = 1; span[data.epos(j)] = 1
            for l in range(L):
                for h in range(H):
                    sc = ld(run(n, xR, {l: swap(trR, trC, l, h, q, span, d, H)})["lg"], q, yF, yR) - base
                    ss = ld(run(n, xR, {l: swap(trR, trS, l, h, q, span, d, H)})["lg"], q, yF, yR) - base
                    score[l, h] += (sc - ss).mean() / len(ks)
                    # map: one source token at a time, all in one batch
                    srcs = list(range(q + 1))
                    dl = torch.cat([swap(trR, trC, l, h, q, torch.eye(T)[s], d, H) for s in srcs])
                    lg = run(n, xR.repeat(len(srcs), 1), {l: dl})["lg"]
                    sh = (ld(lg, q, yF.repeat(len(srcs)), yR.repeat(len(srcs))) - base.repeat(len(srcs))).view(len(srcs), -1).mean(1)
                    for s, v in zip(srcs, sh):               # positions relative to the layout of digit k: stored by offset q - s
                        pmap[l, h, q - s] += v / len(ks)
        order = score.flatten().argsort(descending=True)
        best = divmod(int(order[0]), H)
        second = divmod(int(order[1]), H) if len(order) > 1 else best    # a one-layer, one-head model has no second head: its 'runner-up' is the same head
        sel[n] = dict(head=best, runner_up=second)
        disc[n] = dict(contrast_by_head=[[round(v, 3) for v in row] for row in score.tolist()],
                       shift_by_source_offset={f"L{l + 1}H{h}": [round(v, 2) for v in pmap[l, h].tolist()] for l in range(L) for h in range(H)})
        print(f"[{arm}] discovery model {n:2d} {tap.group:8s} contrast by head (rows: layers) {disc[n]['contrast_by_head']} -> L{best[0] + 1} H{best[1]}", flush=True)

    # ---------------- confirmation
    conf, gates = {}, {p: {} for p in SITES}
    keep = {n: {} for n in world.models}
    per_k_states = {}
    for k in ks:
        j, q = k - 1 - r, data.qpos(k)
        D, ER, EC, ES, gR = triples(a.n_conf, k, r, "confirmation", gen)
        xR, xC, xS = (data.tokens(D, e) for e in (ER, EC, ES))
        yR, yF = data.labels(D, ER, "sum")[:, k], data.labels(D, EC, "sum")[:, k]
        span = torch.zeros(T); span[data.dpos(j)] = 1; span[data.epos(j)] = 1
        states = {}
        for n in world.models:
            tap = world.taps[n]; d, H = tap.d, tap.spec["heads"]
            (l, h), (l2, h2) = sel[n]["head"], sel[n]["runner_up"]
            trR, trC, trS = run(n, xR), run(n, xC), run(n, xS)
            base, own, ownC = ld(trR["lg"], q, yF, yR), trR["lg"][:, q].argmax(-1), trC["lg"][:, q].argmax(-1)
            tP = run(n, xR, {l: swap(trR, trC, l, h, q, span, d, H)})
            tPs = run(n, xR, {l: swap(trR, trS, l, h, q, span, d, H)})
            tRm = run(n, xR, {l: swap(trR, None, l, h, q, span, d, H, "remove")})
            tRd = run(n, xR, {l: swap(trR, None, l, h, q, span, d, H, "random", gen)})
            t2 = run(n, xR, {l2: swap(trR, trC, l2, h2, q, span, d, H)})
            t2s = run(n, xR, {l2: swap(trR, trS, l2, h2, q, span, d, H)})
            tAll, tAllS = all_heads(n, xR, trR, trC, q, span), all_heads(n, xR, trR, trS, q, span)
            f = lambda t: ld(t["lg"], q, yF, yR) - base
            elig = own != ownC
            om = lambda t: (t["lg"][torch.arange(len(own)), q, own] - t["lg"][torch.arange(len(own)), q, yF]) - (trR["lg"][torch.arange(len(own)), q, own] - trR["lg"][torch.arange(len(own)), q, yF])
            rec = dict(shift_c=f(tP), shift_s=f(tPs), full=ld(trC["lg"], q, yF, yR) - base, ru_c=f(t2), ru_s=f(t2s),
                       all_c=f(tAll), all_s=f(tAllS), elig=elig.float(), flip=((tP["lg"][:, q].argmax(-1) == ownC) & elig).float(),
                       flip_all=((tAll["lg"][:, q].argmax(-1) == ownC) & elig).float(),
                       mass=message(trR, l, h, q, span)[1][:, 0], mass_e=message(trR, l, h, q, torch.eye(T)[data.epos(j)])[1][:, 0],
                       rm=om(tRm), rd=om(tRd))
            for kk, v in rec.items():
                keep[n].setdefault(kk, []).append(v)
            states[n] = dict(R=trR, C=trC, S=trS, P=tP, Ps=tPs, All=tAll)
            # the receiving MLP's component reads, for (A)
            states[n]["xin"] = {v: {m: states[n][v]["xin"][(l, m)][:, q] for m in ("gate_proj", "up_proj")} for v in ("R", "C", "P", "Ps")}
        # ---------------- the shared pattern at the anchor q
        def code(pick):                                      # pick(n) -> which run of model n
            rt = {p: {n: (states[n][pick(n)]["res"][p][:, q] - world.norm[(n, p)][0]) / world.norm[(n, p)][1] for n in S0} for p in SITES}
            return {p: (enc[p].code(rt[p]) > 0) for p in SITES}
        g = dict(R=code(lambda n: "R"), C=code(lambda n: "C"), S=code(lambda n: "S"), P=code(lambda n: "P"), Ps=code(lambda n: "Ps"),
                 All=code(lambda n: "All"))
        for m_ in world.models:                              # one model patched, the other nine clean
            g[f"only{m_}"] = code(lambda n, m_=m_: "P" if n == m_ else "R")
        per_k_states[k] = dict(g=g, carry_R=gR if r == 0 else gR, states={n: states[n]["xin"] for n in world.models})
        print(f"[{arm}] confirmation digit {k} done", flush=True)

    bg = torch.Generator().manual_seed(2000)
    for n in world.models:
        tap = world.taps[n]; K_ = {kk: torch.cat(v) for kk, v in keep[n].items()}
        (l, h) = sel[n]["head"]; (l2, h2) = sel[n]["runner_up"]
        conf[n] = dict(group=tap.group, rule=tap.rule, layers=tap.L, head=f"L{l + 1} H{h}", runner_up=f"L{l2 + 1} H{h2}",
                       attention_mass_on_span=round(K_["mass"].mean().item(), 3), attention_mass_on_e_token=round(K_["mass_e"].mean().item(), 3),
                       clean_difference=round(K_["full"].mean().item(), 2),
                       shift_changed_carry=boot(K_["shift_c"], B=a.boot, gen=bg), shift_same_carry=boot(K_["shift_s"], B=a.boot, gen=bg),
                       contrast=boot(K_["shift_c"], K_["shift_s"], B=a.boot, gen=bg),
                       contrast_runner_up=boot(K_["ru_c"], K_["ru_s"], B=a.boot, gen=bg),
                       contrast_all_heads=boot(K_["all_c"], K_["all_s"], B=a.boot, gen=bg),
                       # share of the clean difference that the message moves; only where the model's own answer changes
                       # between R and Dc in at least half of the triples (otherwise the denominator is noise)
                       transfer=round((K_["shift_c"].mean() / K_["full"].mean()).item(), 3) if K_["elig"].mean() >= 0.5 else None,
                       transfer_all_heads=round((K_["all_c"].mean() / K_["full"].mean()).item(), 3) if K_["elig"].mean() >= 0.5 else None,
                       answer_changes=int(K_["elig"].sum()), flips_to_donor=int(K_["flip"].sum()), flips_all_heads=int(K_["flip_all"].sum()),
                       removal_minus_random_own_margin=boot(K_["rm"], K_["rd"], B=a.boot, gen=bg))
        c = conf[n]
        print(f"[{arm}] model {n:2d} {tap.group:8s} {c['head']} mass {c['attention_mass_on_span']:.2f} | clean diff {c['clean_difference']:6.2f} | "
              f"changed {c['shift_changed_carry'][0]:6.2f} same {c['shift_same_carry'][0]:6.2f} contrast {c['contrast']} | runner-up {c['contrast_runner_up'][0]:5.2f} | "
              f"all heads {c['contrast_all_heads'][0]:6.2f} | transfer {c['transfer']} (all {c['transfer_all_heads']}) | flips {c['flips_to_donor']}/{c['answer_changes']} (all {c['flips_all_heads']})", flush=True)

    # ---------------- dictionary: do the features that tell R from Dc follow the message?
    dic = {}
    for si, p in enumerate(SITES):
        C = enc[p].C
        cat = lambda key: torch.cat([per_k_states[k]["g"][key][p] for k in ks])          # [pairs, C]
        gRk, gC, gS, gP, gPs, gAll = (cat(v) for v in ("R", "C", "S", "P", "Ps", "All"))
        carry = torch.cat([per_k_states[k]["carry_R"] for k in ks]).bool()               # the recipient's digit j generates
        diff = gRk != gC
        track = ((gRk == carry[:, None]).float().mean(0) + (gC == ~carry[:, None]).float().mean(0)) / 2    # on exactly when the carry arrives
        per_feat = []
        for i in range(C):
            nd = int(diff[:, i].sum())
            if nd >= 20 or track[i] >= 0.95 or track[i] <= 0.05 or (si, i) in LABEL and LABEL[(si, i)][0] in ("carry1", "nine_below", "prop"):
                per_feat.append(dict(feature=f"{p} {i}", label=LABEL.get((si, i), (None, None))[1], family=LABEL.get((si, i), (None, None))[0],
                                     differs_in=nd, tracks_carry=round(track[i].item(), 3),
                                     switched=None if nd == 0 else round((gP[:, i] == gC[:, i])[diff[:, i]].float().mean().item(), 3),
                                     switched_all_heads=None if nd == 0 else round((gAll[:, i] == gC[:, i])[diff[:, i]].float().mean().item(), 3),
                                     changed_by_same_carry_donor=round((gPs[:, i] != gRk[:, i]).float().mean().item(), 4),
                                     # by direction: the feature is on in R and off in Dc, or the reverse
                                     by_direction={name: dict(triples=int(m_.sum()),
                                                              switched=None if not m_.any() else round((gP[:, i] == gC[:, i])[m_].float().mean().item(), 3),
                                                              switched_all_heads=None if not m_.any() else round((gAll[:, i] == gC[:, i])[m_].float().mean().item(), 3),
                                                              one_model_patched={n: None if not m_.any() else round((cat(f"only{n}")[:, i] == gC[:, i])[m_].float().mean().item(), 3) for n in world.models})
                                                   for name, m_ in (("on_to_off", diff[:, i] & gRk[:, i]), ("off_to_on", diff[:, i] & ~gRk[:, i]))},
                                     switched_one_model_patched={n: None if nd == 0 else round((cat(f"only{n}")[:, i] == gC[:, i])[diff[:, i]].float().mean().item(), 3) for n in world.models}))
        tr_set = (track >= 0.95) | (track <= 0.05)             # on exactly when the carry arrives, or exactly when it does not
        summ = dict(pairs=len(gRk), differing_entries=int(diff.sum()),
                    switched=round((gP == gC)[diff].float().mean().item(), 4), switched_all_heads=round((gAll == gC)[diff].float().mean().item(), 4),
                    unchanged_where_equal=round((gP == gRk)[~diff].float().mean().item(), 5),
                    changed_by_same_carry_donor=round((gPs != gRk).float().sum(1).mean().item(), 3),
                    differing_between_R_and_same_carry_donor=round((gS != gRk).float().sum(1).mean().item(), 3),
                    carry_tracking_features=int(tr_set.sum()),
                    carry_tracking_switched=None if not tr_set.any() else round((gP == gC)[:, tr_set][diff[:, tr_set]].float().mean().item(), 4),
                    carry_tracking_switched_all_heads=None if not tr_set.any() else round((gAll == gC)[:, tr_set][diff[:, tr_set]].float().mean().item(), 4))
        dic[p] = dict(summary=summ, features=sorted(per_feat, key=lambda f_: -f_["differs_in"]))
        print(f"[{arm}] dictionary {p}: {json.dumps(summ)}", flush=True)
        for f_ in dic[p]["features"][:12]:
            print(f"      {f_['feature']:8s} {str(f_['label']):12s} differs {f_['differs_in']:5d} tracks {f_['tracks_carry']:.2f} switched {f_['switched']} (all heads {f_['switched_all_heads']}) same-carry donor changes {f_['changed_by_same_carry_donor']}", flush=True)

    # ---------------- (A) the receiving MLP: reads of the carry-tracking MID features in the selected head's layer
    reads = {}
    gRm = torch.cat([per_k_states[k]["g"]["R"]["MID"] for k in ks]); gCm = torch.cat([per_k_states[k]["g"]["C"]["MID"] for k in ks])
    carry = torch.cat([per_k_states[k]["carry_R"] for k in ks]).bool()
    track = ((gRm == carry[:, None]).float().mean(0) + (gCm == ~carry[:, None]).float().mean(0)) / 2
    feats = [i for i in range(enc["MID"].C) if track[i] >= 0.95 or track[i] <= 0.05]
    for n in world.models:
        l = sel[n]["head"][0]; out = {}
        for m in ("gate_proj", "up_proj"):
            V = comps.V[f"{n}|{l}|{m}"]
            x = {v: torch.cat([per_k_states[k]["states"][n][v][m] for k in ks]).float() for v in ("R", "C", "P", "Ps")}
            for i in feats:
                rd = {v: x[v] @ V[i] for v in x}
                den = (rd["C"] - rd["R"]).pow(2).sum().clamp_min(1e-12)
                out[f"MID {i} {m}"] = dict(slope_changed=round((((rd["P"] - rd["R"]) * (rd["C"] - rd["R"])).sum() / den).item(), 3),
                                           slope_same=round((((rd["Ps"] - rd["R"]) * (rd["C"] - rd["R"])).sum() / den).item(), 3))
        reads[n] = out
    if feats:
        print(f"[{arm}] reads of carry-tracking MID features {feats} in the receiving MLP (slope toward the donor; changed-carry / same-carry donor):", flush=True)
        for n in world.models:
            print(f"      model {n:2d} " + "  ".join(f"{k_}: {v['slope_changed']:.2f}/{v['slope_same']:.2f}" for k_, v in reads[n].items()), flush=True)
    res_all["arms"][arm] = dict(selected=sel, discovery=disc, confirmation=conf, dictionary=dic, receiving_mlp_reads=reads)

json.dump(res_all, open(a.out, "w"), indent=1)
print("written", a.out, flush=True)
