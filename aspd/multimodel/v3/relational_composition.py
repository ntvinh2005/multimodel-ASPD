"""New family-local contrasts for Experiment C's 4089 branches."""

from __future__ import annotations

import random

from aspd.multimodel.v3.temporal import record

DATASET = "experiment-c-relational-composition-v1"
DISCOVERY_POOLS = tuple(range(520, 528))
CONDITIONS = (
    "reference",
    "first_changed",
    "second_changed",
    "both_changed",
    "reversed",
    "alternative",
    "unrelated_labels",
    "unrelated_labels_second",
    "unordered",
    "single",
)
DONOR_PAIRS = (
    ("reference", "first_changed"),
    ("reference", "second_changed"),
    ("reference", "both_changed"),
    ("reference", "unrelated_labels"),
    ("reference", "unrelated_labels_second"),
    ("reference", "unordered"),
    ("reference", "alternative"),
    ("unrelated_labels", "reference"),
    ("unordered", "reference"),
)

# Labels describe the meaning ascribed to the following, unchanged entry.
DESCRIPTIONS = {
    "temporal": ("years", "The restoration ran between"),
    "price": ("prices", "The prices ranged between"),
    "product": ("stock numbers", "The stock run extends between"),
    "geography": ("locations", "The delivery connects"),
    "person": ("people", "The file passed between"),
    "state": ("process stages", "The process moved between"),
    "category": ("colors", "The filter changed between"),
    "weekday": ("days", "The shipment took place between"),
}
WEEKDAY_SCENES = ("Depot", "Mill", "Quay", "Farm", "Yard", "Port", "Mine", "Store")
ENTITIES = {
    "geography": (
        "Lyon Oslo Boston Seoul",
        "Athens Rome Taipei Doha",
        "Dubai Lima Paris Tokyo",
        "Denver Kyoto Perth Turin",
        "Milan Cairo Sydney Lagos",
        "Delhi Krakow Toronto Miami",
        "Dallas Mumbai Manila Hanoi",
        "Dublin Accra Bergen Riga",
    ),
    "person": (
        "Alice Helen Bob David",
        "Nora James Frank Ruth",
        "Emma Louis Grace Oscar",
        "Maya Ivan Peter Rosa",
        "Clara Mark Susan Liam",
        "Diana Adam Rita Colin",
        "Hannah Paul Felix Laura",
        "Elena Jack Marie Simon",
    ),
    "state": (
        "draft review release archive",
        "idle ready running stopped",
        "open restricted locked closed",
        "input parsed verified stored",
        "raw sorted packed shipped",
        "pending approved active expired",
        "queued claimed resolved signed",
        "planned funded built inspected",
    ),
    "category": (
        "red green blue yellow",
        "black white purple orange",
        "cyan pink gray brown",
        "violet indigo amber silver",
        "gold copper bronze ivory",
        "navy coral teal maroon",
        "rose charcoal jade cream",
        "beige salmon olive plum",
    ),
}


def endpoints(domain, i, rng):
    if domain in {"temporal", "price", "product"}:
        base = {"temporal": 1810, "price": 2650, "product": 4700}[domain] + i * 13
        return tuple(str(base + shift) for shift in (0, 2, 5, 7))
    if domain == "weekday":
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        offset = i % len(days)
        return tuple((days + days)[offset : offset + 4])
    words = ENTITIES[domain][i].split()
    rng.shuffle(words)
    return tuple(words)


def render(domain, condition, first, second):
    description, alternative = DESCRIPTIONS[domain]
    meaning = "unrelated" if condition.startswith("unrelated_labels") else "related"
    preamble = f"The entry lists {meaning} {description}. "
    marker = " to "
    if condition == "alternative":
        prefix, marker = f"{alternative} ", " and "
    elif condition == "unordered":
        prefix, marker = "The entry lists two unrelated labels: ", " and "
    elif condition == "single":
        prefix = preamble + "The field names "
    else:
        prefix = preamble + "The field reads from "
    if first is None:
        return prefix + second + ".", [("second_endpoint", len(prefix), second)]
    text = prefix + first + marker + second + "."
    marker_text = marker.strip()
    return text, [
        ("first_endpoint", len(prefix), first),
        ("relation_marker", len(prefix) + len(first) + 1, marker_text),
        ("second_endpoint", len(prefix) + len(first) + len(marker), second),
    ]


def examples(seed):
    rng = random.Random(seed)
    for i, pool in enumerate(DISCOVERY_POOLS):
        rows = []
        for domain in DESCRIPTIONS:
            a, a2, b, b2 = endpoints(domain, i, rng)
            if i % 2:
                a, a2, b, b2 = b, b2, a, a2
            pairs = (
                (a, b),
                (a2, b),
                (a, b2),
                (a2, b2),
                (b, a),
                (a, b),
                (a, b),
                (a, b2),
                (a, b),
                (None, b),
            )
            for condition, (first, second) in zip(CONDITIONS, pairs, strict=True):
                text, spans = render(domain, condition, first, second)
                if domain == "weekday":
                    scene = f"{WEEKDAY_SCENES[i]} log. "
                    text = scene + text
                    spans = [(role, start + len(scene), value) for role, start, value in spans]
                rows.append(
                    record(
                        "discovery",
                        f"discovery/relational-composition/{i:03d}",
                        DATASET,
                        f"{domain}-{condition}",
                        text,
                        spans,
                        metadata={
                            "domain": domain,
                            "condition": condition,
                            "first": first,
                            "second": second,
                        },
                    )
                )
        yield pool, rows
