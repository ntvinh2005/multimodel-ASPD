"""Build matched prefill-only interventions with the existing physical ASPD hooks."""

import hashlib
import random

from design import CANDIDATES, SHARED


class UnavailableControl(ValueError):
    """A matched active control could not realize its predeclared edit."""


def choose_position(active, allowed, norms):
    choices=[i for i in allowed if active[i]]
    if not choices:
        return None
    return max(choices,key=lambda i:(norms[i],-i))


def choose_control(eligible, target, strengths, key):
    if not eligible:
        raise UnavailableControl("No active same-site, same-partition random match")
    candidates=sorted(eligible,key=lambda i:(abs(strengths[i]-target),i))[:12]
    rng=random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"big"))
    return rng.choice(candidates)


def roots(exp, candidates, allowed, gates, values):
    from component_circuit import scale_alias

    nodes=[]
    for site,c in candidates:
        bank=exp.sites[site]["bank"]
        u,v=scale_alias("finance",site,c,exp.factors)
        x=values["finance"][site][0].to(v)
        norm=(x@v).abs()*u.norm()
        at=choose_position(gates[bank][:,c],allowed,norm.tolist())
        if at is not None:
            nodes.append((site,c,at))
    return nodes


def random_patches(exp, chosen, gates, values, key, swap):
    import torch
    from component_circuit import make_patch, scale_alias, write_action

    excluded=set(SHARED)|{pair for parts in CANDIDATES.values() for pair in parts}
    edits=[]
    controls=[]
    for site,c,t in chosen:
        own,read=exp.factors["finance"][site]
        other,other_read=exp.factors["base"][site]
        x=values["finance"][site][0][t].to(read)
        active=gates[exp.sites[site]["bank"]][t].nonzero().flatten().tolist()
        cut=len(own)*3//4
        offered=(read@x)[:,None]*own
        if swap:
            offered=(other_read@x)[:,None]*other-offered
        sizes=offered.norm(dim=1).tolist()
        valid=[i for i in active if (site,i) not in excluded and sizes[i]>1e-12 and (i<cut)==(c<cut)]
        pick=choose_control(valid,sizes[c],sizes,f"{key}|{site}|{c}|{t}|{swap}")
        excluded.add((site,pick))
        if sizes[c]<=1e-12:
            raise UnavailableControl("No positive target displacement at the active anchor")
        target=scale_alias("finance",site,c,exp.factors)
        donor=scale_alias("base",site,c,exp.factors) if swap else (torch.zeros_like(target[0]),target[1])
        actor=scale_alias("finance",site,pick,exp.factors)
        control_donor=scale_alias("base",site,pick,exp.factors) if swap else None
        support=torch.zeros(len(gates[exp.sites[site]["bank"]]),device=exp.device,dtype=torch.bool)
        support[t]=True
        tap,fn=make_patch(site,support,actor,control_donor,(target,donor))

        def checked(x, fn=fn, target=target, donor=donor, t=t):
            out=fn(x)
            wanted=(write_action(x[t:t+1],donor)-write_action(x[t:t+1],target)).norm()
            if not torch.isfinite(out).all() or not torch.isclose(out[t].norm(),wanted,atol=2e-6,rtol=2e-5):
                raise UnavailableControl("Matched displacement failed at the realized native input")
            return out

        edits.append((tap,checked))
        controls.append({"target":[site,c,t],"control":[site,pick,t],"clean_target_norm":sizes[c],
                         "clean_unscaled_control_norm":sizes[pick]})
    return tuple(edits),controls
