"""Check the archived inputs and published component evidence against the GPU receipt."""
import argparse
from hashlib import sha256
from pathlib import Path

from packet import OWNERS, digest, read, write


def check(run, prior, public_path, head_path):
    data = read(public_path)
    terminal = read(run / "complete.json")
    start = read(run / "start.json")
    resume = read(run / "resume-source.json")
    assert data["identity"] == start
    assert all(terminal[k] == value for k, value in start.items())
    for name, checksum in terminal["files"].items():
        assert digest(run / name) == checksum
    for name, checksum in resume["files"].items():
        assert digest(prior / name) == checksum
        if name != "start.json":
            assert digest(run / name) == checksum

    assert data["counts"] == {"A": 14, "B": 14, "F": 4, "T": 14, "C": 14}
    assert len({r["id"] for r in data["cases"]}) == 14
    head = read(head_path)
    assert head["graph_sha256"] == digest(run / "T-promised-return.json")
    assert head["snapshot"] == start["snapshot"]
    assert data["phase_c_diagnostics"]["head-component-readback"] == head
    assert data["phase_c_diagnostics"]["promised-diagnostics"]["base"][
        "heads_after_source_ablation"
    ]["status"] == "UNMEASURED_MISSING_SOURCE_HOOK"

    finite_edges = union_edges = response_pairs = 0
    for case in data["cases"]:
        stored = read(run / f"T-{case['id']}.json")["graphs"]
        for anchor in OWNERS:
            graph = case["graphs"][anchor]
            assert graph["status"] == "MEASURED"
            assert all(graph[k] == v for k, v in stored[anchor].items())
            union_edges += len(graph["edges"])
            for m in OWNERS:
                ranks = [e["owners"][m]["rank"] for e in graph["edges"] if e["owners"][m]["rank"]]
                assert sorted(ranks) == list(range(1, len(ranks) + 1))
                assert len(ranks) <= 20
            for e in graph["edges"]:
                assert e["source"][2] <= e["receiver"][2]
                if "exact" in e:
                    assert set(e["exact"]) == set(OWNERS)
                    finite_edges += 1

        causal = case["causal"]
        raw = read(run / f"C-{case['id']}.json")
        assert causal["status"] == raw["status"] == "MEASURED"
        for arm, row in causal["arms"].items():
            assert row["fixed"] == raw["arms"][arm]["fixed"]
            for public, original in zip(row.get("generation", ()),
                                        raw["arms"][arm].get("generation", ()), strict=True):
                assert "text" not in public
                assert public["sha256"] == sha256(original["text"].encode()).hexdigest()
            response_pairs += len(causal["behavior"].get("pairs", {}).get(arm, ()))
    assert (union_edges, finite_edges, response_pairs) == (741, 41, 120)
    return {"status": "PASS", "job": start["job"], "coverage": data["counts"],
            "archive_files": len(resume["files"]), "sealed_gpu_files": len(terminal["files"]),
            "union_edges": union_edges, "paired_finite_edge_occurrences": finite_edges,
            "same_run_response_pairs": response_pairs, "public_data_sha256": digest(public_path),
            "native_hashes": start["native_hashes"], "snapshot": start["snapshot"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "prior", "public_results", "head_readback", "receipt"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    if a.receipt.exists():
        raise FileExistsError(a.receipt)
    write(a.receipt, check(a.run, a.prior, a.public_results, a.head_readback))
    print(a.receipt.read_text(), end="")
