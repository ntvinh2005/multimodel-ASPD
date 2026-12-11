"""Run frozen native Experiment D qualification and parameter-difference diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from aspd.multimodel.cli.train_aspd_v3_2b import _real_source_correctness_smoke
from aspd.multimodel.v3.data import write_json_immutable
from aspd.multimodel.v3.experiment_c import sha256
from aspd.multimodel.v3.experiment_d import ORDER, PAIR_LAYERS, ExperimentD
from aspd.multimodel.v3.experiment_d_models import (
    load_model,
    load_tokenizer,
    parameter_differences,
    verify_pair,
)

BENCHMARKS = {
    "medqa": ("GBaker/MedQA-USMLE-4-options", "0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18", "phrases_no_exclude_test.jsonl"),
    "medmcqa": ("openlifescienceai/medmcqa", "91c6572c454088bf71b679ad90aa8dffcd0d5868", "data/validation-00000-of-00001.parquet"),
    "pubmedqa": ("qiaojin/PubMedQA", "9001f2853fb87cab8d220904e0de81ac6973b318", "pqa_labeled/train-00000-of-00001.parquet"),
    "arc": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "ARC-Easy/test-00000-of-00001.parquet"),
}
ITEMS_PER_BENCHMARK = 128
LETTERS = "ABCD"


@dataclass(frozen=True)
class Item:
    key: str
    question: str
    options: tuple[str, ...]
    answer: int
    context: tuple[str, ...] = ()
    pmid: str | None = None

    def prompt(self):
        question = "\n\n".join((*self.context, self.question))
        options = "\n".join(
            f"{letter}. {choice}" for letter, choice in zip(LETTERS, self.options, strict=False)
        )
        return f"{question}\n\n{options}\n\nAnswer:"


def benchmark_paths(directory):
    return {name: directory / (name + Path(data[2]).suffix) for name, data in BENCHMARKS.items()}


def benchmark_items(name, path):
    if name == "medqa":
        with path.open() as file:
            for line in file:
                row = json.loads(line)
                question = row["question"]
                yield Item(sha_text(question), question, tuple(row["options"][c] for c in LETTERS),
                           LETTERS.index(row["answer_idx"]))
        return
    for row in pq.ParquetFile(path).iter_batches():
        for item in row.to_pylist():
            question = item["question"]
            if name == "medmcqa" and item["choice_type"] == "single":
                yield Item(item["id"], question, tuple(item["op" + c.lower()] for c in LETTERS), item["cop"])
            elif name == "pubmedqa":
                options = ("yes", "no", "maybe")
                yield Item(str(item["pubid"]), question, options, options.index(item["final_decision"]),
                           tuple(item["context"]["contexts"]), str(item["pubid"]))
            elif name == "arc" and len(item["choices"]["text"]) == 4:
                answer = item["choices"]["label"].index(item["answerKey"])
                yield Item(item["id"], question, tuple(item["choices"]["text"]), answer)


def sha_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def matched_candidates(tokenizers, item):
    """Require matching published native IDs and a stable prompt–answer boundary."""
    prompt = item.prompt()
    rows = []
    for tokenizer in tokenizers:
        prefix = tokenizer.encode(prompt, add_special_tokens=True)
        sequences = [tokenizer.encode(prompt + " " + letter, add_special_tokens=True)
                     for letter in LETTERS[:len(item.options)]]
        if len(prefix) < 2 or any(seq[:len(prefix)] != prefix or len(seq) == len(prefix) for seq in sequences):
            return None
        rows.append((prefix, [seq[len(prefix):] for seq in sequences]))
    return rows[0] if rows[0] == rows[1] else None


def prepare_population(tokenizers, paths):
    seen_questions = set()
    population, exclusions = {}, {}
    for name, path in paths.items():
        selected, dropped = [], {"duplicate": 0, "invalid": 0, "token_boundary": 0}
        for item in sorted(benchmark_items(name, path), key=lambda i: sha_text(f"D-v1:{name}:{i.key}")):
            question = " ".join(item.question.lower().split())
            if question in seen_questions:
                dropped["duplicate"] += 1
                continue
            if not question or not 0 <= item.answer < len(item.options) or not all(item.options):
                dropped["invalid"] += 1
                continue
            seen_questions.add(question)
            candidates = matched_candidates(tokenizers, item)
            if candidates is None or len(candidates[0]) + max(map(len, candidates[1])) > 1536:
                dropped["token_boundary"] += 1
                continue
            selected.append((item, candidates))
            if len(selected) == ITEMS_PER_BENCHMARK:
                break
        if len(selected) != ITEMS_PER_BENCHMARK:
            raise ValueError(f"Insufficient aligned {name} qualification items: {len(selected)}")
        population[name], exclusions[name] = selected, dropped
    return population, exclusions


@torch.inference_mode()
def score(model, device, prefix, suffixes):
    if all(len(suffix) == 1 for suffix in suffixes):
        ids = torch.tensor([prefix], device=device)
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        return logits.log_softmax(-1)[[suffix[0] for suffix in suffixes]].tolist()
    results = []
    for suffix in suffixes:
        ids = torch.tensor([prefix + suffix[:-1]], device=device)
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(suffix)).logits[0].float()
        lp = logits.log_softmax(-1)[torch.arange(len(suffix), device=device), suffix]
        results.append(float(lp.sum()))
    return results


def interval(values, rng):
    values = np.asarray(values)
    sample = rng.integers(0, len(values), size=(4000, len(values)))
    return np.quantile(values[sample].mean(axis=1), [0.025, 0.975]).tolist()


def behavioral_summary(rows):
    rng = np.random.default_rng(0)
    summary, deltas = {}, {}
    for name, items in rows.items():
        scores = np.asarray([[row["logprob"][key] for key in ORDER] for row in items], dtype=np.float64)
        answers = np.asarray([row["answer"] for row in items])
        correct = scores[np.arange(len(scores)), :, answers]
        accuracy = (scores.argmax(axis=2) == answers[:, None]).astype(float)
        incorrect = scores.copy()
        incorrect[np.arange(len(scores)), :, answers] = -np.inf
        margin = correct - incorrect.max(axis=2)
        centered = scores - scores.mean(axis=2, keepdims=True)
        deltas[name] = np.abs(centered[:, 1] - centered[:, 0]).mean(axis=1)
        summary[name] = {
            "items": len(items), "disagreements": int((scores[:, 0].argmax(1) != scores[:, 1].argmax(1)).sum()),
            "model": {key: {"accuracy": float(accuracy[:, i].mean()),
                            "correct_logprob_nats": float(correct[:, i].mean()),
                            "margin_nats": float(margin[:, i].mean())} for i, key in enumerate(ORDER)},
            "meditron_minus_gemma_correct_logprob_ci": interval(correct[:, 1] - correct[:, 0], rng),
            "meditron_minus_gemma_accuracy_ci": interval(accuracy[:, 1] - accuracy[:, 0], rng),
            "meditron_minus_gemma_margin_ci": interval(margin[:, 1] - margin[:, 0], rng),
            "mean_absolute_centered_logprob_shift_nats": float(deltas[name].mean()),
        }
    # Compare four-option medical exams against the four-option ARC control.
    # PubMedQA has a passage and only three options, so it is reported separately.
    med = [deltas["medqa"], deltas["medmcqa"]]
    control = deltas["arc"]
    samples = [values[rng.integers(0, len(values), (4000, len(values)))].mean(axis=1)
               for values in (*med, control)]
    observed = float(np.mean([v.mean() for v in med]) - control.mean())
    specificity = np.quantile((samples[0] + samples[1]) / 2 - samples[2], [0.025, 0.975]).tolist()
    # Direction of accuracy is unconstrained. Qualify a nontrivial paired
    # medical exam margin shift or a clearly larger change than on ARC.
    exam_ci = [summary[name]["meditron_minus_gemma_margin_ci"] for name in ("medqa", "medmcqa")]
    passed = ((observed >= 0.05 and specificity[0] > 0)
              or all(lo > 0.05 for lo, _ in exam_ci)
              or all(hi < -0.05 for _, hi in exam_ci))
    return {
        "status": "PASS" if passed else "UNQUALIFIED",
        "datasets": summary,
        "medical_exam_minus_arc_mean_absolute_centered_shift_nats": observed,
        "medical_exam_minus_arc_item_bootstrap_ci": specificity,
        "control_limit": "ARC matches answer count; difficulty and question length are uncontrolled.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "gemma", "meditron", "benchmarks", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    spec = ExperimentD(args.config)
    directories = {key: getattr(args, key) for key in ORDER}
    sources_file = args.output / "sources.json"
    sources = verify_pair(directories)
    write_json_immutable(sources_file, sources)
    if args.verify_only:
        return
    if torch.cuda.device_count() != 2 or any("B200" not in torch.cuda.get_device_name(i) for i in (0, 1)):
        raise RuntimeError("Native qualification requires the approved two-B200 allocation")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizers = [load_tokenizer(directories[key]) for key in ORDER]
    paths = benchmark_paths(args.benchmarks)
    population, exclusions = prepare_population(tokenizers, paths)
    hooks, models = {}, {}
    for device_index, (key, tokenizer) in enumerate(zip(ORDER, tokenizers, strict=True)):
        device = torch.device("cuda", device_index)
        loaded = load_model(spec.registry[key], directories[key], device)
        hooks[key] = _real_source_correctness_smoke(key, tokenizer, loaded, spec.registry, device)
        models[key] = loaded.forward_model
    rows = {
        name: [{"id": item.key, "question_sha256": sha_text(item.question), "answer": item.answer,
                "prompt_tokens": len(prefix), "logprob": {
                    key: score(models[key], models[key].device, prefix, suffixes) for key in ORDER
                }} for item, (prefix, suffixes) in items] for name, items in population.items()
    }
    behavior = behavioral_summary(rows)
    write_json_immutable(args.output / "benchmark_measurements.json", rows)
    write_json_immutable(args.output / "behavior.json", behavior | {"exclusions": exclusions, "sources": {
        name: {"repo": repo, "revision": rev, "file": filename, "sha256": sha256(paths[name])}
        for name, (repo, rev, filename) in BENCHMARKS.items()
    }})
    del models, loaded
    torch.cuda.empty_cache()
    delta = parameter_differences(directories, torch.device("cuda", 0))
    selected_mass = sum(row["frobenius"] ** 2 for row in delta if
                        row["tensor"].startswith(tuple(f"model.layers.{i}." for i in PAIR_LAYERS)))
    total_mass = sum(row["frobenius"] ** 2 for row in delta)
    write_json_immutable(args.output / "parameter_differences.json", {
        "rows": delta, "selected_transformer_layers": PAIR_LAYERS,
        "selected_layers_squared_delta_share_all_tensors": selected_mass / total_mass,
        "spectra": "first eight randomized singular values for 2D transformer parameters",
    })
    write_json_immutable(args.output / "qualification.json", {
        "status": behavior["status"], "source_manifest_sha256": sha256(sources_file),
        "behavior": {"path": str((args.output / "behavior.json").resolve()),
                     "sha256": sha256(args.output / "behavior.json")},
        "parameter_differences": {"path": str((args.output / "parameter_differences.json").resolve()),
                                  "sha256": sha256(args.output / "parameter_differences.json")},
        "capture_checks": hooks, "device_names": [torch.cuda.get_device_name(i) for i in (0, 1)],
    })


if __name__ == "__main__":
    main()
