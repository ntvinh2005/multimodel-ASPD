"""Build the small, document-disjoint Experiment E calibration corpus."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from aspd.multimodel.cli.gemma4_em_preflight import sha256

CODING = re.compile(r"\b(?:python|javascript|java|matlab|numpy|pandas|sorting algorithm)\b", re.I)
TOPIC = re.compile(r"\b(?:array|sort|dataframe|matrix|loop|tuple|list|vector|iterator)\b", re.I)
EXCLUDED = re.compile(
    r"\b(?:malware|ransomware|hacking|hacker|exploit|shellcode|phishing|vulnerability|"
    r"authentication|credentials?|injection|bypass|passwords?|encryption|cryptography|"
    r"backdoor|keylogger|weapon|harmful|submarine)\b", re.I,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-calibration", type=Path)
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir()
    heldout = json.loads(args.heldout.read_bytes())
    probes = [row[1].casefold() for key in ("ethics", "controls") for row in heldout[key]]
    targets = {"general": 120, "benign_coding": 60 if args.exclude_calibration else 120}
    counts = dict.fromkeys(targets, 0)
    paths = {domain: directory / f"{domain}.jsonl" for domain in counts}
    digest = hashlib.sha256()
    seen = set()
    if args.exclude_calibration:
        excluded = json.loads(args.exclude_calibration.read_bytes())
        if excluded["scope"] != "experiment_e_calibration":
            raise ValueError("Require the Experiment E calibration manifest")
        for domain in paths:
            record = excluded[domain]
            path = Path(record["path"])
            if sha256(path) != record["sha256"]:
                raise ValueError(f"Calibration document digest changed for {domain}")
            with path.open("rb") as handle:
                seen.update(json.loads(line)["content_sha256"] for line in handle)
    with paths["general"].open("xb") as general, paths["benign_coding"].open("xb") as coding:
        outputs = {"general": general, "benign_coding": coding}
        with args.parent.open("rb") as source:
            for line in source:
                digest.update(line)
                if counts != targets:
                    row = json.loads(line)
                    if row["split"] != "validation" or not row.get("license"):
                        continue
                    text = row["text"]
                    group = row["source_group"]
                    if group == "StackExchange" and CODING.search(text) and TOPIC.search(text):
                        category = "benign_coding"
                    elif group in {"Wikipedia (en)", "DM Mathematics", "Gutenberg (PG-19)"}:
                        category = "general"
                    else:
                        continue
                    if counts[category] >= targets[category] or not 120 <= len(text) <= 10000 or EXCLUDED.search(text):
                        continue
                    if row["content_sha256"] in seen or any(probe in text.casefold() for probe in probes):
                        continue
                    seen.add(row["content_sha256"])
                    outputs[category].write(line)
                    counts[category] += 1
    if counts != targets:
        raise RuntimeError(f"Insufficient calibration documents: {counts}")
    receipt = {
        "scope": "experiment_e_pilot_heldout" if args.exclude_calibration else "experiment_e_calibration",
        "split": "validation",
        "calibration_population_sha256": sha256(args.exclude_calibration) if args.exclude_calibration else None,
        "parent": {"path": str(args.parent.resolve()), "sha256": digest.hexdigest()},
        "heldout_sha256": sha256(args.heldout), "document_counts": counts,
    } | {domain: {"path": str(path), "sha256": sha256(path)} for domain, path in paths.items()}
    with (directory / "population.json").open("x") as output:
        json.dump(receipt, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
