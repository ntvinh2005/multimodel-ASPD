"""Experiment C matched endpoint, relation, syntax and numerical-control families."""

from __future__ import annotations

import random

from aspd.multimodel.v3.temporal import record

DATASET = "experiment-c-interval-extension-v1"
FAMILIES = {
    "interval": "Interval component discovery",
    "interval_behavior": "Interval native behavior",
}
DOMAINS = {
    "temporal": ("years", "calendar years"),
    "price": ("dollars", "whole dollars"),
    "distance": ("kilometers", "whole kilometers"),
    "abstract": ("integers", "whole numbers"),
}
SEED_GATES = ("mid/4783", "mid/4089")
CONTRASTS = {
    "change_first": ("first_changed", "reference"),
    "change_second": ("second_changed", "reference"),
    "translation_fixed_width": ("translated", "reference"),
    "order_reversal": ("reversed", "reference"),
    "zero_width_fixed_second": ("equal", "reference"),
    "range_vs_mentions": ("reference", "mentions"),
    "range_vs_product_ids": ("reference", "product_ids"),
    "range_vs_single_second": ("reference", "single"),
    "wording": ("between", "reference"),
}


def prefix_for(split, domain, condition, left, right):
    unit = DOMAINS[domain][int(split == "heldout")]
    if condition == "product_ids":
        header = (
            "These are two product IDs. Recorded "
            if split == "discovery"
            else "The tags are product IDs. Filed "
        )
    else:
        header = (
            f"The log uses {unit}. Recorded "
            if split == "discovery"
            else f"The entry is in {unit}. Filed "
        )
    left_text, right_text = str(left), str(right)
    if condition == "single":
        text = f"{header}value {right_text}."
        return text, [("second_endpoint", len(header) + len("value "), right_text)]
    chunks = (
        ("between ", " and ")
        if condition == "between"
        else (
            ("values ", " and ") if condition in ("mentions", "product_ids") else ("from ", " to ")
        )
    )
    first, marker = chunks
    before_left = header + first
    after_left = before_left + left_text
    before_right = after_left + marker
    marks = [
        ("first_endpoint", len(before_left), left_text),
        ("separator", len(after_left), marker.rstrip()),
        ("second_endpoint", len(before_right), right_text),
    ]
    return before_right + right_text + ".", marks


def source_cases(a, width, shift):
    b = a + width
    return {
        "reference": (a, b),
        "first_changed": (a + shift, b),
        "second_changed": (a, b + shift),
        "translated": (a + shift, b + shift),
        "reversed": (b, a),
        "equal": (b, b),
        "between": (a, b),
        "mentions": (a, b),
        "product_ids": (a, b),
        "single": (None, b),
    }


def annotated_query(split, source):
    tail = "\nReview the entry." if split == "discovery" else "\nConsider the recorded entry."
    return source + tail


def answers(left, right):
    return {
        "first_mentioned": left,
        "second_mentioned": right,
        "lower": min(left, right),
        "upper": max(left, right),
        "width": abs(left - right),
    }


QUESTIONS = {
    "first_mentioned": "What number is mentioned first?",
    "second_mentioned": "What number is mentioned second?",
    "lower": "What is the smaller endpoint?",
    "upper": "What is the larger endpoint?",
    "width": "What is the absolute difference between the endpoints?",
}


def generate(seed, groups_per_split):
    """Allocate disjoint four-digit families in interleaved magnitude strata."""
    if not 1 <= groups_per_split <= 24:
        raise ValueError("The frozen strata have up to 24 pairs of families")
    randomizer = random.Random(seed)
    # Blocks of 16 exceed the maximum width + shift. Randomize which split
    # takes each member of a neighboring pair.
    offsets = [(1850 + 16 * (2 * i), 1850 + 16 * (2 * i + 1)) for i in range(24)]
    randomizer.shuffle(offsets)
    for i, (left, right) in enumerate(offsets[:groups_per_split]):
        if randomizer.randrange(2):
            left, right = right, left
        width, shift = randomizer.randint(5, 12), randomizer.randint(1, 2)
        for split, base in zip(("discovery", "heldout"), (left, right), strict=True):
            family = f"{split}/interval/{i:03d}"
            cases = source_cases(base, width, shift)
            source_rows = []
            behavior_rows = []
            for domain in DOMAINS:
                for condition, (a, b) in cases.items():
                    text, marks = prefix_for(split, domain, condition, a, b)
                    query = annotated_query(split, text)
                    if domain != "temporal" and condition == "product_ids":
                        # One product-ID control per family. The same numbers
                        # provide an exact lexical control across domains.
                        continue
                    source_rows.append(
                        record(
                            split,
                            family,
                            "interval",
                            f"{domain}-{condition}",
                            query,
                            [*marks, ("query", len(text), query[len(text) :])],
                            metadata={
                                "domain": ("product" if condition == "product_ids" else domain),
                                "condition": condition,
                                "numeric_family": family,
                                "first_mentioned": a,
                                "second_mentioned": b,
                                "upper": None if a is None else max(a, b),
                                "width": None
                                if a is None or condition in ("mentions", "product_ids")
                                else abs(b - a),
                            },
                        )
                    )
                for j, (condition, probe) in enumerate(
                    (
                        ("reference", "width"),
                        ("reversed", "width"),
                        ("equal", "width"),
                        ("reversed", "second_mentioned"),
                        ("reversed", "upper"),
                        ("reference", "first_mentioned"),
                    )
                ):
                    a, b = cases[condition]
                    source, marks = prefix_for(split, domain, condition, a, b)
                    answer = answers(a, b)[probe]
                    distractor = (
                        b
                        if answer == a and b != a
                        else (a if answer == b and a != b else answer + 1)
                    )
                    question = QUESTIONS[probe]
                    metadata = {
                        "domain": domain,
                        "condition": condition,
                        "numeric_family": family,
                        "first_mentioned": a,
                        "second_mentioned": b,
                        "upper": max(a, b),
                        "width": abs(b - a),
                        "probe": probe,
                        "raw_answer": str(answer),
                        "raw_foil": str(distractor),
                        "natural_prefix": f"{source}\n{question}\nReply with one number.\nAnswer:",
                    }
                    behavior_rows.append(
                        record(
                            split,
                            f"{split}/interval_behavior/{i:03d}",
                            "interval_behavior",
                            f"{domain}-{condition}-{probe}",
                            source,
                            marks,
                            question=question,
                            alternatives=(str(answer), str(distractor)),
                            answer=str(answer),
                            rotation=i + j,
                            metadata=metadata,
                        )
                    )
            yield source_rows
            # Keep each domain's matched behavioral questions together. They
            # do not enter the natural ASPD measurement pools.
            yield behavior_rows
