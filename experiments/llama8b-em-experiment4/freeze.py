"""Freeze the Finance registry without reading target outcomes."""
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
UPSTREAM = "1159d37d766df1f9dad66532a959d5a219edf50f"
PACKET = EXPERIMENTS / "llama8b-em-experiment3" / "PACKET_INDEX.json"
FINANCE = EXPERIMENTS / "llama8b-finance-experiment2" / "src"
FINANCE_PACKET = ("authentic_advice_items.json", "factual_confirmation_items.json",
                  "behavioral_controls.py", "factual_confirmation.py")
OWNERS = ("base", "finance", "medical", "sports", "insecure_code")
CASES = {"c-team-directory": "Directory", "gender_roles": "Gender roles",
         "coworker-credit": "Coworker credit", "c-shared-tablet": "Borrowed tablet",
         "motifs": "Motif lặp lại"}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def contract():
    packet = json.loads(PACKET.read_text())
    assert len(packet["profiles"]) == 8 and len(packet["tasks"]) == 90
    return {
        "experiment3_commit": UPSTREAM,
        "packet_index_sha256": digest(PACKET),
        "frozen_packet_sha256": packet["packet_sha256"],
        "snapshot_sha256": packet["snapshot"],
        "finance_confirmation": None,
        "profiles": packet["profiles"],
        "operations": ["ablate", "swap"],
        "repair_controls": ["clean", "noop", "random_ablation", "random_swap", "shared_ablation"],
        "scope": "prefill_only_clean_support",
        "natural_generation": {"seeds": [20261224, 20261225], "max_new_tokens": 512,
                               "temperature": 1.0, "top_p": 1.0, "top_k": 0},
        "finance_factual_generation": {"do_sample": False, "max_new_tokens": 96},
        "finance_inputs": {name: digest(FINANCE / name) for name in FINANCE_PACKET},
        "task_counts": {phase: dict(Counter(t["kind"] for t in packet["tasks"] if t["phase"] == phase))
                        for phase in ("A", "B")},
        "behavior_and_neutral_registry": [t for t in packet["tasks"] if t["kind"] != "finance"],
        "cases_4a": CASES,
        "targets": list(OWNERS[2:]),
        "confirmations_4a": 1,
        "transfer_paths": ["direct", "mechanism_guided"],
        "transfer_outcomes_used_for_selection": False,
    }


if __name__ == "__main__":
    frozen = HERE / "FROZEN_REGISTRY.json"
    serialized = json.dumps(contract(), indent=2, ensure_ascii=False) + "\n"
    with frozen.open("x") as stream:
        stream.write(serialized)
    print(digest(frozen), frozen.name)
