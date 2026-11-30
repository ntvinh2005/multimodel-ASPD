"""New prompt families for the discovery-frozen Experiment C confirmation."""

from __future__ import annotations

import random

from aspd.multimodel.v3.temporal import record

DATASET = "experiment-c-relational-confirmation-v1"
POOLS = tuple(range(528, 536))
DOMAINS = ("temporal", "price", "product", "weekday")
CONDITIONS = (
    "reference",
    "frame_change",
    "marker_change",
    "context_paraphrase",
    "first_changed",
    "role_linked",
    "role_independent",
)
PAIRS = (
    ("reference", "frame_change"),
    ("reference", "marker_change"),
    ("reference", "context_paraphrase"),
    ("reference", "first_changed"),
    ("role_linked", "role_independent"),
)
OPENINGS = {
    "temporal": (
        "The exhibition lasted",
        "The repair continued",
        "The partnership ran",
        "The lease extended",
        "The factory operated",
        "The service remained",
        "The exhibit stayed",
        "The station operated",
    ),
    "price": (
        "The bids varied",
        "The offers ranged",
        "The fees ran",
        "The costs varied",
        "The rates ranged",
        "The estimates ran",
        "The quotes varied",
        "The charges ranged",
    ),
    "product": (
        "The serials extend",
        "The listings run",
        "The labels range",
        "The batches run",
        "The sequence extends",
        "The numbered stock runs",
        "The entries range",
        "The records run",
    ),
    "weekday": (
        "The rehearsal ran",
        "The event lasted",
        "The sale continued",
        "The fair ran",
        "The trial continued",
        "The repairs lasted",
        "The clinic ran",
        "The workshop continued",
    ),
}
PARAPHRASES = {
    "temporal": (
        "The exhibition ran",
        "The repair lasted",
        "The partnership continued",
        "The lease ran",
        "The factory ran",
        "The service operated",
        "The exhibit ran",
        "The station stayed",
    ),
    "price": (
        "The bids ranged",
        "The offers varied",
        "The fees varied",
        "The costs ranged",
        "The rates varied",
        "The estimates varied",
        "The quotes ranged",
        "The charges varied",
    ),
    "product": (
        "The serials range",
        "The listings extend",
        "The labels run",
        "The batches range",
        "The sequence runs",
        "The numbered stock ranges",
        "The entries run",
        "The records range",
    ),
    "weekday": (
        "The rehearsal lasted",
        "The event ran",
        "The sale lasted",
        "The fair lasted",
        "The trial ran",
        "The repairs continued",
        "The clinic operated",
        "The workshop lasted",
    ),
}
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def render(prefix, left, a, separator, b):
    first_start = len(prefix) + len(left) + 1
    marker_start = first_start + len(a) + 1
    second_start = marker_start + len(separator) + 1
    return (
        f"{prefix}{left} {a} {separator} {b}.",
        [
            ("first_endpoint", first_start, a),
            ("relation_marker", marker_start, separator),
            ("second_endpoint", second_start, b),
        ],
    )


def examples(seed):
    rng = random.Random(seed)
    multipliers = list(range(len(POOLS)))
    rng.shuffle(multipliers)
    for group, pool in enumerate(POOLS):
        rows = []
        for domain in DOMAINS:
            j = multipliers[group]
            if domain == "weekday":
                start = (group + 3) % len(WEEKDAYS)
                a, a2, b = (WEEKDAYS[(start + off) % len(WEEKDAYS)] for off in (0, 1, 3))
            else:
                base = {"temporal": 1940, "price": 3301, "product": 6231}[domain] + j * 11
                a, a2, b = map(str, (base, base + 2, base + 5))
                if group % 2:
                    a, a2, b = b, str(base + 7), a
            opening = OPENINGS[domain][group] + " "
            # The linked and independent contexts hold the measured field
            # exactly fixed. The surface prefix changes only outside the field.
            foil_label = opening.strip().split()[1]
            for condition, prefix, left, first, separator in (
                ("reference", opening, "from", a, "to"),
                ("frame_change", opening, "between", a, "and"),
                ("marker_change", opening, "from", a, "through"),
                ("context_paraphrase", PARAPHRASES[domain][group] + " ", "from", a, "to"),
                ("first_changed", opening, "from", a2, "to"),
                (
                    "role_linked",
                    f"In the {foil_label} log, the values form a pair. The field reads ",
                    "from",
                    a,
                    "to",
                ),
                (
                    "role_independent",
                    f"In the {foil_label} log, the values appear by chance. The field reads ",
                    "from",
                    a,
                    "to",
                ),
            ):
                text, spans = render(prefix, left, first, separator, b)
                rows.append(
                    record(
                        "confirmation",
                        f"confirmation/relational-composition/{group:03d}",
                        DATASET,
                        f"{domain}-{condition}",
                        text,
                        spans,
                        metadata={
                            "domain": domain,
                            "condition": condition,
                            "first": first,
                            "second": b,
                        },
                    )
                )
        yield pool, rows
