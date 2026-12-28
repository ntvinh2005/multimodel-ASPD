"""Read-only full source-file integrity and frozen ASPD manifest preflight."""
from pathlib import Path
import argparse
from aspd.multimodel.llama_four.native import source_layouts, verify_snapshot
from aspd.multimodel.llama_four.settings import Settings, atomic_json
from evidence_index import provenance

ROOT=Path(__file__).resolve().parents[2]
ASSETS=ROOT/"experiment-f-pinned-llama-assets-main100m"
CONFIG=ROOT/"llama-base-finance-two-owner/configs/llama_four_aspd/experiment_f/base_finance_100m_continuation.json"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    p=provenance()
    cfg=Settings.read(CONFIG)
    source,_=source_layouts(cfg)
    for owner,item in source.items():
        verify_snapshot(item,ASSETS/owner,verify_weights=True)
        print(f"{owner} files SHA-256 verified",flush=True)
    atomic_json(args.out,{"status":"SOURCE_FILES_VERIFIED","checkpoint":p,
                          "models":{m:{"repo":v["repo"],"revision":v["revision"],
                                      "metadata":v["metadata_sha256"],"shards":v["shards"]}
                                    for m,v in source.items()},
                          "effective_hash_evidence":"Pinned training and Experiment 1 replay receipts; recheck on native load."})


if __name__=="__main__":
    main()
