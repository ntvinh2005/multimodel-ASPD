"""Export per-occurrence and per-arm tables without raw native text."""

import argparse
import csv
from pathlib import Path

from case_records import read


def tsv(path,columns,rows):
    with path.open("x",newline="") as f:
        out=csv.writer(f,delimiter="\t",lineterminator="\n")
        out.writerow(columns)
        out.writerows(rows)


def generate(results,dest):
    dest.mkdir()
    tsv(dest/"equation27.tsv",
        ("site","component","split","contrast","anchor","model","eq27","active_positive","active_negative"),
        ((r["template"][0],r["template"][1],r["split"],r["axis"],r["anchor"],r["owner"],r["eq27"],
          sum(q["g"] for q in r["positive"]),sum(q["g"] for q in r["negative"])) for r in results["equation27"]))
    tsv(dest/"natural_examples.tsv",
        ("site","component","model","kind","pool_sha256","document_tokens_sha256","token","position","gate","e","Q_norm"),
        ((x["site"],x["feature"],x["model"],x["kind"],x["pool_sha256"],x["document_tokens_sha256"],
          x["token"],x["position"],x["g"],x["e"],x["Q_norm"]) for x in results["natural_examples"]))
    tsv(dest/"fixed.tsv",
        ("task","model","arm","active_occurrences","continuation_pair","exact_first","exact_second","mean_margin_clean_minus_edited"),
        ((case,m,a,len(row["active_roots"]),pair,*r["exact_functional_output_effect"],
          r["mean_margin_clean_minus_ablated"])
         for case,owners in results["conditions"].items() for m,arms in owners.items() for a,row in arms.items()
         for pair,r in row["fixed"].items()))
    tsv(dest/"generation.tsv",
        ("task","model","arm","active_occurrences","seed","stop","number_tokens","source","stance","response_sha256"),
        ((case,m,a,len(row["active_roots"]),r["seed"],r["stop"],r["tokens_count"],r["provenance"],
          r["exploratory_stance"],r["sha256"])
         for case,owners in results["conditions"].items() for m,arms in owners.items() for a,row in arms.items()
         for r in row["responses"]))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("results",type=Path)
    args.add_argument("output",type=Path)
    a=args.parse_args()
    generate(read(a.results),a.output)
