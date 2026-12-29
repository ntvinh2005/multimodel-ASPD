"""Verify preselected key/value interaction with finite edge and exact-digit checks."""
from __future__ import annotations

import numpy as np

from experiments.toy_completion_v1.core import sequence_edge
from experiments.toy_shared_v1.edits import clean_coeff, run_edit, unit_random
from experiments.toy_shared_v1.run import bank

from .edits import bank_group, combo, contrast, edits, view
from .stats import summary


def score_and_digit(arm, logits):
    actual = logits[:,arm.q,:10].float()
    return np.stack(((actual[:,1]-actual[:,0]).cpu().numpy(),actual.argmax(1).cpu().numpy()),axis=-1)


def measure_routing(cube, plan, digit, off, bootstrap):
    R = plan["receiver"]
    layer = R[0][0]
    B = plan["positions"][str(digit)]["local"]["group"]
    values = [n for n in plan["A"] if n[:2]==[layer,"v_proj"]]
    keys = [n for n in B if n[:2]==[layer,"k_proj"]]
    if not keys or not values:
        return {}
    data, roles, finite = {}, {}, []
    passing = []
    for bit in (0,1):
        root = f"c{bit}s9"
        arm = view(cube,root)
        other = f"c{bit}s{off}"
        switched = f"c{1-bit}s9"
        reverse = 1 - 2*bit
        outbit = int(off==10)
        receiver = bank_group(arm,R)[0]
        a = edits(arm,bank_group(arm,values),switched)
        b = edits(arm,bank_group(arm,keys),other)
        effects = combo(arm,a,b,capture=receiver)
        y = [r for r,_ in effects]
        native = contrast([arm.score(cube.clean[k]) for k in (root,switched,other,f"c{1-bit}s{off}")],reverse)
        z = contrast(y,reverse)
        cuts = combo(arm,a,b,clamp=(bank(receiver,clean_coeff(arm,receiver)),))
        blocked = z-contrast([r for r,_ in cuts],reverse)
        replay = [run_edit(arm,clamp=(bank(receiver,c),))[0] for _,c in effects]
        random = tuple(bank(sh,d,unit_random(sh,84701+arm.tap.n)) for sh,d,_ in b)
        norm_z = contrast([r for r,_ in combo(arm,a,random)],reverse)
        matrix=(layer,"o_proj")
        coeffs = [c[matrix] for _,c in effects]
        joint_read=(coeffs[3]-coeffs[1]-coeffs[2]+coeffs[0]).norm(dim=1).cpu().numpy()
        edits_full = edits(arm,bank_group(arm,plan["A"]),switched)
        transit_full = edits(arm,bank_group(arm,B),other)
        arm.score = lambda logits, arm=arm: score_and_digit(arm,logits)
        digits = [x[:,1] for x,_ in combo(arm,edits_full,transit_full)]
        exact = {k:(d==goal).astype(float) for k,(d,goal) in
                 enumerate(zip(digits,(bit,1-bit,outbit,outbit),strict=True))}
        metrics=dict(interaction=z, blocked=blocked, receiver_replay=contrast(replay,reverse),
                     rand_interaction=norm_z, read_mixed_norm=joint_read,
                     **{f"exact_digit_{i}":v for i,v in exact.items()})
        bounds=dict(effect=z-.10*native, blocked=blocked-.20*z, randomized=z-norm_z,
                    read=joint_read, replay=metrics["receiver_replay"])
        stats={k:summary(v,bootstrap) for k,v in bounds.items()}
        passing.append(all(v["ci95"][0]>0 for v in stats.values()))
        data[str(bit)]={k:v.tolist() for k,v in metrics.items()}
        roles[str(bit)]=dict(effects={k:summary(v,bootstrap) for k,v in metrics.items()},bounds=stats)
    ranks = {tuple(e["source"]):e for e in plan["positions"][str(digit)]["ranked_edges"]}
    raw_k = sorted(keys,key=lambda n:-ranks.get(tuple(n),{}).get("rank",0))[:2]
    for needle in raw_k:
        candidate = ranks.get(tuple(needle),{}).get("target",R[0])
        for label in ("c0s9","c1s9",f"c0s{off}",f"c1s{off}"):
            state=view(cube,label)
            detail=sequence_edge(state.tap,state.comps,state.gates["ER"],tuple(needle[:2]),tuple(candidate[:2]),
                                 needle[2],candidate[2],state.tokens["ER"],candidate[3],source_positions=[needle[3]])
            finite.append(dict(source=needle,target=candidate,state=label,first_order=detail["first_order_context"].tolist(),
                               finite=detail["finite_effect"].tolist()))
    return dict(values=values,keys=keys,raw=data,estimates=roles,finite=finite,passed=all(passing))
