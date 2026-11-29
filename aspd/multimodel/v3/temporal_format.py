"""Matched date quartets and estimators for Temporal Phase 2 Experiment B."""

from __future__ import annotations

import calendar
import random
from collections import defaultdict
from datetime import date

import numpy as np

DATASET = "temporal-experiment-b-format-v2"
FIELDS = ("day", "month", "year")
POINTS = ("date_completion", "suffix_midpoint", "suffix_completion", "query")
CONDITIONS = ("no_suffix", "identical", "paraphrased", "unrelated")
SPLITS = ("discovery", "heldout")
# Each suffix places its midpoint at a sentence boundary. No suffix mentions dates or numbers.
SUFFIXES = {
    "discovery": (
        ("The clerk filed the page.", " The folder stayed on the desk."),
        ("The assistant stored the sheet.", " The file remained on the table."),
        ("The hallway was empty.", " The lift was out of service."),
        ("The lamp cast a shadow.", " The curtain brushed the wall."),
    ),
    "heldout": (
        ("The team saved the record.", " The document stayed in the cabinet."),
        ("The staff retained the note.", " The paper remained in the cupboard."),
        ("The garden path was wet.", " The flowers were covered with dew."),
        ("The audience was quiet.", " The singer stepped off the stage."),
    ),
}
QUERIES = {
    "discovery": ("What {field} does the date specify?", "Which {field} is given in the date?"),
    "heldout": ("Give the {field} stated in the record.", "Which {field} appears in the record?"),
}
FIELD_LABELS = {"day": "day of the month", "month": "month", "year": "year"}


def answer(value: date, field: str) -> str:
    if field == "month":
        return calendar.month_name[value.month]
    return str(getattr(value, field))


def format_date(value: date, form: str) -> str:
    if form == "iso":
        return value.isoformat()
    return f"{value.day} {calendar.month_name[value.month]} {value.year}"


def dates(seed: int, excluded: set[str] | None = None):
    """Return disjoint date pairs, with 20 pairs for each field in each split."""
    rng = random.Random(seed)
    used = set(excluded or ())
    pairs = {}
    for split, years in zip(SPLITS, (range(1950, 1990), range(2025, 2065)), strict=True):
        values = []
        for field in FIELDS:
            for _ in range(20):
                while True:
                    base = date(rng.choice(years), rng.randint(1, 12), rng.randint(1, 28))
                    choices = {
                        "day": [x for x in range(1, 29) if x != base.day and (x < 10) == (base.day < 10)],
                        "month": [x for x in range(1, 13) if x != base.month],
                        "year": [x for x in years if x != base.year],
                    }
                    changed = base.replace(**{field: rng.choice(choices[field])})
                    keys = {base.isoformat(), changed.isoformat()}
                    if not keys & used:
                        used.update(keys)
                        break
                # Both dates serve as donor and recipient, in both formats.
                values.append((field, base, changed))
        pairs[split] = values
    return pairs


def examples(seed: int, excluded: set[str] | None = None):
    for split, pairs in dates(seed, excluded).items():
        for group_index, (field, base, changed) in enumerate(pairs):
            group = f"{split}/format/{group_index:03d}"
            prefix = (
                f"Record Q{group_index + 100}. The date written on the form is "
                if split == "discovery"
                else f"Case Z{group_index + 100}. The register gives the date as "
            )
            for form, code in (("day_first", "AC"), ("iso", "BD")):
                for cell, value, other in zip(code, (base, changed), (changed, base), strict=True):
                    core = prefix + format_date(value, form)
                    for suffix in range(-1, 4):
                        points = {"date_completion": len(core)}
                        text = core
                        if suffix >= 0:
                            left, right = SUFFIXES[split][suffix]
                            text += "\n" + left
                            points["suffix_midpoint"] = len(text)
                            text += right
                            points["suffix_completion"] = len(text)
                        for query, question in enumerate(QUERIES[split]):
                            prompt = text + "\n" + question.format(field=FIELD_LABELS[field]) + "\nAnswer:"
                            yield {
                                "id": f"{group}/{cell}/{suffix}/{query}", "group": group, "split": split,
                                "field": field, "format": form, "cell": cell, "date": value.isoformat(),
                                "answer": answer(value, field), "foil": answer(other, field),
                                "suffix": suffix, "query": query, "prompt": prompt,
                                "boundaries": {**points, "query": len(prompt)},
                            }


def symmetric_contrasts(vectors: dict[tuple[str, int], np.ndarray]) -> dict[str, float]:
    """Two assignment directions per pair and the two diagonals as the common baseline."""
    def mean_cos(pairs):
        values = []
        for a, b in pairs:
            for i, j in ((0, 1), (1, 0)):
                left, right = vectors[a, i], vectors[b, j]
                norm = np.linalg.norm(left) * np.linalg.norm(right)
                if norm == 0:
                    return None
                values.append(float(np.dot(left, right) / norm))
        return float(np.mean(values))

    semantic = mean_cos(("AB", "CD"))
    surface = mean_cos(("AC", "BD"))
    baseline = mean_cos(("AD", "BC"))
    if any(v is None for v in (semantic, surface, baseline)):
        return {}
    return {"semantic": semantic - baseline, "format": surface - baseline, "gap": semantic - surface}


def variant_pairs(condition: str, query_match: str):
    """Balance wording assignment without tying a suffix or query to a date or format."""
    suffixes = {
        "no_suffix": ((-1, -1),), "identical": ((0, 0), (1, 1), (2, 2), (3, 3)),
        "paraphrased": ((0, 1),), "unrelated": ((2, 3),),
    }[condition]
    queries = {"same": ((0, 0), (1, 1)), "paraphrased": ((0, 1),)}[query_match]
    return tuple(zip_pair for a, b in suffixes for x, y in queries for zip_pair in (((a, x), (b, y)),))


def summarize_vectors(rows, vectors, kind):
    """Aggregate all wording assignments inside the date-pair bootstrap unit."""
    groups = defaultdict(dict)
    for row in rows:
        groups[row["group"]][row["cell"], row["suffix"], row["query"]] = row
    for group, items in groups.items():
        field = next(iter(items.values()))["field"]
        for condition in CONDITIONS:
            points = ("date_completion", "query") if condition == "no_suffix" else POINTS
            for query_match in ("same", "paraphrased"):
                variants = variant_pairs(condition, query_match)
                for point in points:
                    arrays = []
                    for pair in variants:
                        selected = {(cell, arm): vectors.get((items[cell, *variant]["id"], point, kind))
                                    for cell in "ABCD" for arm, variant in enumerate(pair)}
                        if any(value is None for value in selected.values()):
                            break
                        arrays.append(selected)
                    if len(arrays) != len(variants):
                        continue
                    for layer in range(len(next(iter(arrays[0].values())))):
                        contrasts = [symmetric_contrasts({key: val[layer] for key, val in a.items()})
                                     for a in arrays]
                        if all(contrasts):
                            yield {"group": group, "field": field, "condition": condition, "query_match": query_match,
                                   "point": point, "layer": layer, "kind": kind,
                                   **{key: float(np.mean([c[key] for c in contrasts])) for key in contrasts[0]}}


def paired_ci(values, seed=731027, resamples=2000):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {"n": 0, "mean": None, "ci95": None}
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(resamples, len(values)))].mean(axis=1)
    return {"n": len(values), "mean": float(values.mean()),
            "ci95": np.quantile(means, [.025, .975]).tolist()}


def transfer_pairs(cell):
    index = "ABCD".index(cell)
    return {
        "same_format_different_date": "ABCD"[index ^ 2],
        "cross_format_different_date": "ABCD"[index ^ 3],
        "cross_format_same_date": "ABCD"[index ^ 1],
    }
