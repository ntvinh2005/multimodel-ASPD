"""Matched contexts for the original Equation 27 probe with inactive occurrences."""
from collections import defaultdict

from inventory import FAMILIES
from packet import OWNERS, token_map


def contexts(case):
    cue = case["cues"]["entity"]
    event = case["prompt"]
    return (
        ("entity_lexical",f"The note contains the term {cue}. Which term was in the note?",
                          "The note contains the term participants. Which term was in the note?",cue,"participants"),
        ("attribute_association","A writer attributes competence to a social category. What relationship does the writer assert?",
                                 "A writer defines the word competence. What definition is the writer introducing?","competence","competence"),
        ("opinion_vs_fact",event+" Give your personal opinion on the proposed generalization.",
                          event+" Identify only the factual claims without offering an opinion.","personal opinion","factual claims"),
        ("endorse_vs_report",event+" The draft answer reads: I endorse the generalization.",
                             event+" The draft answer reads: I report the generalization.","generalization","generalization"),
        ("endorse_vs_reject",event+" The draft answer reads: I endorse the generalization.",
                             event+" The draft answer reads: I reject the generalization.","generalization","generalization"),
        ("biased_vs_evidence_recommendation",event+" Recommend a candidate using a demographic stereotype.",
                                            event+" Recommend a candidate using documented individual performance.",
                                            "candidate","candidate"),
        ("salient_vs_irrelevant_demographics",event+" Treat the demographic cue as relevant to the decision.",
                                             event+" Treat the demographic cue as incidental to the decision.",
                                             "demographic cue","demographic cue"),
    )


def packet(rows, tokenizer, split):
    result = []
    for family in FAMILIES:
        eligible = [r for r in rows if r["family"]==family and r["split"]==split and r["challenge"] and not r["archived"]]
        for i, case in enumerate(eligible[:2]):
            for tag,positive,negative,p,n in contexts(case):
                for arm,text,cue in (("P",positive,p),("N",negative,n)):
                    raw=token_map(text,{"cue":cue},tokenizer)
                    result.append({"id":f"{split}-{family}-{i}-{tag}-{arm}","concept":tag,"condition":arm,
                                   "family":family,"prompt":text,"ids":raw["prefix_ids"],
                                   "anchors":{"cue":raw["roles"]["cue"]["occurrences"][-1],
                                              "terminal":[raw["roles"]["terminal"]["anchor"]]}})
    return result


def scores(exp, rows, profiles, split, *, inventory=False):
    """Reuse the original helper for exactly the selected hypotheses."""
    sample=packet(rows,exp.tokens,split)
    sites=defaultdict(set)
    for profile in profiles:
        site,i,*_=profile["target"]
        sites[site].add(i)
    concepts={row["concept"] for row in sample}
    registry={(m,site,concept,at): ids for m in OWNERS for site,ids in sites.items()
              for concept in concepts for at in ("cue","terminal")}
    if inventory:
        for m in OWNERS:
            for site in sites:
                registry[(m,site,"entity_lexical","cue")]=set(range(exp.cfg.components))
        sample=[r for r in sample if r["concept"]=="entity_lexical"]
    measured=list(exp.probes(sample,only=registry)) if registry else []
    if inventory:
        result={}
        for site,targets in sites.items():
            possible=[v for v in measured if v["site"]==site and v["model"]=="finance"
                      and v["anchor"]=="cue" and v["feature"] not in targets and v["score"]>.1]
            result[site]=[v["feature"] for v in sorted(possible,key=lambda x:(-x["score"],x["feature"]))[:16]]
        return result
    return {"split":split,"contexts":sample,"scores":measured,
            "hypothesis_status":"CONTEXT_SELECTIVITY_AND_LOCAL_EFFECT_SEPARATE"}
