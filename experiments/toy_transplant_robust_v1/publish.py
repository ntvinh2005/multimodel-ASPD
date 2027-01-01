"""Publish all attempted policies, controls, and matched-state outcomes."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from experiments.toy_distributed_v1.run import load_json
from experiments.toy_recipient_adaptation_v1.verify import arrays
from experiments.toy_transplant_ceiling_v1.fit import QUERIES
from experiments.toy_transplant_ceiling_v1.publish import checksums
from experiments.toy_transplant_verification_v1.publish import table, values
from experiments.toy_transplant_verification_v1.run import CELLS

from .policy import INCUMBENT, Policy, RobustRuntime
from .verify import verify

LABELS = {"native":"Native","incumbent":"Previous transplant","best":"Frozen candidate",
          "confidence":"Confidence family","state":"State family","scaling":"Scaling family",
          "random":"Matched random","recipient":"Matched recipient-only"}


def tables(out, runs, attempts):
    table(out/"development_attempts.csv",
          ["family","policy","kind","cutoff","ramp","generate_retention","mixed_guard","cap","dose","blend",
           "carry","no_carry","one_step","one_hop","two_hop","three_hop","four_hop","mixed","true_sum9","false_sum9",
           "dev_constraints_pass"],
          ((x["family"],p["name"],p["kind"],p["cutoff"],p["ramp"],p["generate"],p["mix_guard"],p["cap"],
            p["dose"],p["blend"],*[x["metrics"][k] for k in ("carry","no_carry","one_step","one_hop","two_hop",
                "three_hop","four_hop","mixed","true_s9","false_s9")],all(x["constraints"].values()))
           for x in attempts if (p:=x["policy"])))
    table(out/"confirmation_cohorts.csv",
          ["seed","contrast","cohort","n","exact","digit","overflow","propagated_digit","exact_delta",
           "ci95_low","ci95_high","corrected_vs_native","corrupted_vs_native","paired_wins","paired_losses"],
          ((seed,contrast,cohort,r["n"],r["edited"]["exact"],r["edited"]["digits"],r["edited"]["overflow"],
            r["edited"]["propagation"],r["difference"]["exact"],*r["ci95"]["exact"],
            r["corrected"],r["corrupted"],r["comparison_wins"],r["comparison_losses"])
           for seed,run in runs.items() for contrast, sectors in run["general"].items() for cohort,r in sectors.items()))
    table(out/"matched_states.csv",["seed","arm","state","n","correct","overflow_ones","margin","ci95_low","ci95_high"],
          ((seed,arm,cell,row["n"],row["correct"],row["predicted_1"],*values(row["margin"]))
           for seed,run in runs.items() for arm,v in run["matched"]["arms"].items() for cell,row in v["cells"].items()))
    table(out/"matched_contrasts.csv",["seed","minus","measure","change","ci95_low","ci95_high"],
          ((seed,arm,key,*values(m)) for seed,r in runs.items() for arm,stats in r["matched"]["contrasts"].items()
           for key,m in ({"target_true":stats["true_propagation"],"target_false":stats["false_carry_sum9"]} |
                         {f"interaction_{k}":v for k,v in stats["interaction"].items()}).items()))
    table(out/"write_budgets.csv", ["seed","split","arm","expected_active","within_1pct","over_1pct",
                                   "nominal_norm_sum","realized_norm_sum"],
          ((seed,split,arm,row["expected_active"],row["within_1pct"],row["over_1pct"],
            row["nominal_norm_sum"],row["realized_norm_sum"])
           for seed,run in runs.items() for split,profile in run["budgets"].items() for arm,row in profile.items()))


def diagnosis_tables(out, diagnosis):
    table(out/"digit_diagnosis.csv", ["cohort","query_token","n","native_correct","incumbent_correct","corrected","corrupted"],
          ((cohort,12+q,r["n"],r["native_correct"][q],r["prior_correct"][q],r["corrected"][q],r["corrupted"][q])
           for cohort,r in diagnosis["by_digit"].items() for q in range(6)))
    table(out/"probe_calibration.csv",["query_token","predictor","state","n","positives","accuracy","false_positive","false_negative"],
          ((p,kind,key,v["n"],v["positive_n"],v["accuracy"],v["false_positive_n"],v["false_negative_n"])
           for p,group in diagnosis["calibration_metrics"].items() for kind,a in group.items() for key,v in a.items()))


def gate_attribution(raw, policy):
    """Describe false predictions from the frozen run without fitting or reranking."""
    result = arrays(raw/"matched_predictions.npz")
    inputs = arrays(raw/"test_matched_inputs.npz")
    n = len(inputs["operands"])
    estimated = torch.from_numpy(result["estimated_states"])
    estimates = {q: {"joint":estimated[:,i,:1],"confidence":estimated[:,i,1:2],"states":estimated[:,i,2:]}
                 for i,q in enumerate(QUERIES)}
    bank = torch.load(raw/"policy_model.pt", weights_only=True, map_location="cpu")
    helpers = SimpleNamespace(dose=bank["dose"])
    old = RobustRuntime.scales(helpers,estimates,INCUMBENT)
    new = RobustRuntime.scales(helpers,estimates,Policy(**policy))
    new_receiver = new.get((12,"receiver"),new[12]).reshape(n,6).numpy()
    old_receiver = old[12].reshape(n,6).numpy()
    new_false = result["best_digits"][:,1,0]==1
    old_false = result["incumbent_digits"][:,1,0]==1
    emerged = new_false & ~old_false
    delta = inputs["operands"][:,4,0,:].sum(-1) - inputs["operands"][:,1,0,:].sum(-1)
    subsets = {"source_edit_1_to_5":delta<=5,"source_edit_6_to_9":delta>5}
    return {
        "new_false_vs_incumbent": int(emerged.sum()),
        "prevented_false_vs_incumbent":int((old_false & ~new_false).sum()),
        "new_false_old_receiver_off":int((emerged & (old_receiver[:,1]==0)).sum()),
        "new_false_old_receiver_on":int((emerged & (old_receiver[:,1]>0)).sum()),
        "new_false_candidate_receiver_on":int((emerged & (new_receiver[:,1]>0)).sum()),
        "true_and_false_by_source_span": {k:{"n":int(use.sum()),
            "incumbent_true":int((result["incumbent_digits"][use,4,0]==1).sum()),
            "candidate_true":int((result["best_digits"][use,4,0]==1).sum()),
            "incumbent_false":int(old_false[use].sum()),"candidate_false":int(new_false[use].sum())}
            for k,use in subsets.items()}
    }


def panel_payload(target, lock, development, diagnosis, runs):
    payload = {"policy":lock["policy"],"stop":lock["stop"],
               "rounds":development["rounds"],"diagnosis":diagnosis,"seeds":{}}
    retained = ("carry","no_carry","one_step","one_hop","two_hop","three_hop","four_hop","mixed")
    for seed, run in runs.items():
        payload["seeds"][seed] = {"general":{k:{c:{"exact":r["edited"]["exact"],"against":r["comparison"]["exact"],
                     "n":r["n"],"change":r["difference"]["exact"],"ci":r["ci95"]["exact"],
                     "corrections":r["comparison_wins"],"corruptions":r["comparison_losses"]}
                     for c,r in block.items() if c in retained} for k,block in run["general"].items()},
                     "matched":run["matched"],"budget":run["budgets"]["general"],"verdict":run["verdict"],
                     "causal":run.get("causal")}
    target.write_text(json.dumps(payload,separators=(",",":"))+"\n")


def plots(out, runs, development, diagnosis):
    with PdfPages(out/"figures.pdf") as doc:
        fig, ax = plt.subplots(figsize=(9,4),layout="constrained")
        labels=["overflow","digit 5","digit 4","digit 3","digit 2","units"]
        colors = dict(one_step="#8e4d52", mixed="#986f2b",carry="#427085")
        for i,name in enumerate(colors):
            rows=diagnosis["by_digit"][name]
            delta = np.array(rows["corrected"])-np.array(rows["corrupted"])
            ax.bar(np.arange(6)+(i-1)*.24, 100*delta/rows["n"],.22,label=name,color=colors[name])
        ax.axhline(0,color="gray",lw=1)
        ax.set(xticks=range(6),xticklabels=labels,ylabel="Incumbent net digit accuracy change (pp)",
               title="Where the previous transplant helps and harms")
        ax.legend()
        doc.savefig(fig)
        plt.close(fig)
        fig, (first,second)=plt.subplots(1,2,figsize=(12,4.3),layout="constrained")
        for i,family in enumerate(("confidence","state","scaling")):
            r=[x for x in development["attempts"] if x["family"]==family]
            first.scatter([i]*len(r),[100*x["metrics"]["carry"] for x in r],alpha=.65)
        first.axhline(100*development["reference"]["incumbent"]["carry"],color="#605f62",ls="--",label="Incumbent")
        first.set(xticks=range(3),xticklabels=["Confidence","State","Position and group"],
                  ylabel="Development exact carry (%)",title="Bounded policy search")
        first.legend()
        a=runs["3003"]["matched"]["arms"]
        for arm in ("native","incumbent","best","random","recipient"):
            second.plot(range(6),[100*a[arm]["cells"][c]["predicted_1"]/a[arm]["cells"][c]["n"] for c in CELLS],
                        "-o",label=LABELS[arm])
        second.set(xticks=range(6),xticklabels=CELLS,ylabel="Overflow 1 (%)",title="Locked six-state assay")
        second.legend(fontsize=8)
        doc.savefig(fig)
        plt.close(fig)


def publish(args):
    args.out.mkdir()
    raw = args.out/"raw"
    shutil.copytree(args.run,raw)
    for path in (args.log,args.storage,args.recovery):
        if path is not None:
            shutil.copy2(path,raw/path.name)
    lock, dev, diagnosis = (load_json(raw/f"{name}.json") for name in ("freeze","development","diagnosis"))
    runs={"3003":load_json(raw/"result.json")}
    verdict={"primary":verify(raw,args.archive,args.weak_run)}
    if runs["3003"]["verdict"]["success"]:
        assert args.replication is not None
        rep = raw/"replication"
        rep.mkdir()
        for seed in (3001,3002):
            p=rep/f"seed-{seed}"
            shutil.copytree(args.replication/f"seed-{seed}",p)
            runs[str(seed)] = load_json(p/"result.json")
            verdict[str(seed)] = verify(p,args.archive,args.weak_run,source=raw)
    (args.out/"verification.json").write_text(json.dumps(verdict,indent=2)+"\n")
    tables(args.out,runs,dev["attempts"])
    diagnosis_tables(args.out,diagnosis)
    gates = gate_attribution(raw,lock["policy"])
    (args.out/"gate_attribution.json").write_text(json.dumps(gates,indent=2)+"\n")
    panel_payload(args.dashboard,lock,dev,diagnosis,runs)
    plots(args.out,runs,dev,diagnosis)
    checksums(args.out)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("archive","weak-run","run","log","storage","out","dashboard"):
        p.add_argument(f"--{key}",type=Path,required=True)
    p.add_argument("--recovery",type=Path)
    p.add_argument("--replication",type=Path)
    publish(p.parse_args())
