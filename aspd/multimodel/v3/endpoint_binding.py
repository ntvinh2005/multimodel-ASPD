"""Controlled endpoint pairs, including a same-numeral pairing swap."""

from __future__ import annotations

import random

from aspd.multimodel.v3.interval_extension import prefix_for, source_cases
from aspd.multimodel.v3.temporal import record

DATASET = "experiment-c-endpoint-binding-v1"
DOMAINS = ("temporal", "price")
FAMILIES = {"discovery": 8, "heldout": 24}
BACKGROUND = {"discovery": range(512, 520), "heldout": range(536, 560)}


def multiple(a, b, c, d, header):
    values = (
        ("other_first", a),
        ("other_second", b),
        ("first_endpoint", c),
        ("second_endpoint", d),
    )
    text, spans = header, []
    for delimiter, (role, number) in zip(("from ", " to ", "; from ", " to "), values, strict=True):
        text += delimiter
        value = str(number)
        spans.append((role, len(text), value))
        text += value
    return text + ".", spans


def examples(seed):
    rng = random.Random(seed)
    blocks = list(range(sum(FAMILIES.values())))
    rng.shuffle(blocks)
    for split, n in FAMILIES.items():
        for index in range(n):
            base = 1300 + 16 * blocks.pop()
            width, shift = rng.randint(3, 6), rng.choice((1, 2))
            rows = []
            for domain in DOMAINS:
                case = source_cases(base, width, shift)
                for condition, (left, right) in case.items():
                    text, spans = prefix_for(split, domain, condition, left, right)
                    if condition == "product_ids":
                        label = {
                            "temporal": "Calendar archive tags. ",
                            "price": "Price catalog tags. ",
                        }[domain]
                        text = label + f"from {left} to {right}."
                        left_text = str(left)
                        spans = [
                            ("first_endpoint", len(label) + 5, left_text),
                            ("second_endpoint", len(label) + 5 + len(left_text) + 4, str(right)),
                        ]
                    rows.append(make_row(split, domain, index, condition, left, right, text, spans))
                a, b = case["reference"]
                c, d = base + 10, base + 13
                header = {"temporal": "Calendar ranges. ", "price": "Dollar ranges. "}[domain]
                if index % 2:
                    a, b, c, d = c, d, a, b
                for condition, endpoints in (
                    ("multi_reference", (a, b, c, d)),
                    ("multi_swapped_first", (c, b, a, d)),
                ):
                    text, spans = multiple(*endpoints, header=header)
                    rows.append(
                        make_row(
                            split,
                            domain,
                            index,
                            condition,
                            endpoints[2],
                            endpoints[3],
                            text,
                            spans,
                            earlier=endpoints[:2],
                        )
                    )
            yield rows


def make_row(split, domain, index, condition, first, second, text, spans, *, earlier=None):
    group = f"{split}/endpoint-binding/{index:03d}"
    return record(
        split,
        group,
        "endpoint_binding",
        f"{domain}-{condition}",
        text,
        spans,
        metadata={
            "domain": domain,
            "condition": condition,
            "first_mentioned": first,
            "second_mentioned": second,
            "earlier_pair": earlier,
            "upper": None if first is None else max(first, second),
            "absolute_difference": None if first is None else abs(first - second),
        },
    )
