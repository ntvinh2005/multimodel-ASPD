"""Independent corpus for separating ordered meanings from range frames."""

from __future__ import annotations

import random

from aspd.multimodel.v3.temporal import record

DATASET = "experiment-c2-ordered-symbols-v1"
FAMILIES = 10
FIRST_POOL = 512
COLOR_SETS = (
    "red blue green yellow",
    "black white orange purple",
    "pink brown cyan gray",
    "gold silver beige cream",
    "navy teal ivory lime",
    "turquoise violet maroon aqua",
    "indigo crimson coral amber",
    "olive bronze ruby jade",
    "mint plum peach salmon",
    "tan mauve azure rose",
)
NATURAL_CONDITIONS = (
    "forward",
    "reverse",
    "equal",
    "near",
    "same_distance",
    "unordered",
    "single",
    "wording",
)
CONTEXT_PAIRS = (
    ("a0-b0-forward", "a0-b0-reverse", "direction"),
    ("a0-b1-forward", "a0-b1-reverse", "direction"),
    ("a1-b0-forward", "a1-b0-reverse", "direction"),
    ("a1-b1-forward", "a1-b1-reverse", "direction"),
    ("a0-b0-forward", "listed_order", "listed_order"),
    ("a0-b0-forward", "irrelevant_order", "irrelevant_order"),
    ("a0-b0-forward", "rank_translation", "rank_translation"),
    ("a0-b0-forward", "paraphrase", "paraphrase"),
    ("a0-b0-forward", "nearer", "distance"),
    ("a0-b0-forward", "connector", "connector"),
)
NATURAL_PAIRS = tuple(("forward", condition, condition) for condition in NATURAL_CONDITIONS[1:])


def expression(prefix, first, second, connector=" to ", start="From "):
    if first is None:
        opening = prefix + "Only "
        return opening + second + ".", [("second_endpoint", len(opening), second)]
    opening = prefix + start
    right = len(opening) + len(first) + len(connector)
    return opening + first + connector + second + ".", [
        ("first_endpoint", len(opening), first),
        ("second_endpoint", right, second),
    ]


def ranks_text(names, ranks, listed, irrelevant, paraphrase):
    if paraphrase:
        assignment = "; ".join(f"{names[j]} has rank {ranks[j]}" for j in listed)
        return f"Rank assignments: {assignment}. Unused labels: {', '.join(irrelevant)}. "
    assignment = "; ".join(f"{names[j]}={ranks[j]}" for j in listed)
    return f"Ranks: {assignment}. Unused labels: {', '.join(irrelevant)}. "


def context_family(family, rng):
    names = COLOR_SETS[family].split()
    rng.shuffle(names)
    listed = tuple(rng.sample(range(4), 4))
    distractors = ("north", "south", "east")
    # The two assignments contain the same ranks and use the same listed names.
    # Pairs always cross their first and second two symbols, not list positions.
    base = (1, 3, 5, 7) if family % 2 == 0 else (5, 7, 1, 3)
    opposite = tuple(min(base) + max(base) - value for value in base)
    rows = []

    def add(condition, first, second, ranks, order=listed, d=distractors, alt=False, marker=" to "):
        text, spans = expression(
            ranks_text(names, ranks, order, d, alt), names[first], names[second], marker
        )
        delta = ranks[second] - ranks[first]
        pair, flip = divmod(len(rows), 2)
        alternate_magnitude = abs(delta) + (1 if (family + pair) % 2 else -1)
        foil = alternate_magnitude if delta > 0 else -alternate_magnitude
        distractor_values = [-delta, foil, -foil]
        rng.shuffle(distractor_values)
        distractor_values.insert((family + pair + 2 * flip) % 4, delta)
        options = dict(zip("ABCD", (f"{v:+d}" for v in distractor_values), strict=True))
        expected = next(label for label, value in options.items() if int(value) == delta)
        question = "What is the signed rank change (second rank minus first rank)?"
        choices = "  ".join(f"{label}. {value}" for label, value in options.items())
        item = record(
            "discovery",
            f"c2/assigned/{family:02d}",
            DATASET,
            condition,
            f"{text}\n{question}\n{choices}\nAnswer:",
            spans,
            metadata={
                "domain": "assigned",
                "family_index": family,
                "condition": condition,
                "first": names[first],
                "second": names[second],
                "rank_delta": delta,
                "rank_map": dict(zip(names, ranks, strict=True)),
                "listed": [names[j] for j in order],
                "irrelevant": list(d),
            },
        )
        item.update(
            options=options,
            expected=expected,
            continuations={label: f" {label}" for label in options},
        )
        rows.append(item)

    for first, second in ((0, 2), (0, 3), (1, 2), (1, 3)):
        stem = f"a{first}-b{second - 2}"
        add(f"{stem}-forward", first, second, base)
        add(f"{stem}-reverse", first, second, opposite)
    add("listed_order", 0, 2, base, order=listed[::-1])
    add("irrelevant_order", 0, 2, base, d=distractors[::-1])
    add("rank_translation", 0, 2, tuple(value + 1 for value in base))
    add("paraphrase", 0, 2, base, alt=True)
    # Hold fixed both endpoint labels and signed direction.
    near = (base[0], base[1], base[2] - (1 if base[2] > base[0] else -1), base[3])
    if len(set(near)) != len(near):
        raise ValueError("Duplicate assigned rank in the magnitude contrast")
    add("nearer", 0, 2, near)
    add("connector", 0, 2, base, marker=" through ")
    return rows


NATURAL = {
    "years": ("These are years in a linear timeline.", None),
    "weekdays": (
        "Use one Monday-through-Sunday week without wrapping.",
        (
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ),
    ),
    "months": (
        "Use one January-through-December year without wrapping.",
        (
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ),
    ),
    "chapters": ("These chapters use increasing page order.", None),
    "letters": ("Read alphabetically from A through Z.", tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")),
    "grades": (
        "The rank order low to high is bronze, silver, gold, platinum.",
        (
            "bronze",
            "silver",
            "gold",
            "platinum",
        ),
    ),
    "codes": ("These are indexed catalog codes.", None),
    "cities": ("These are place names.", ("Oslo", "Paris", "Cairo", "Lima", "Rome", "Seoul")),
    "people": ("These are contacts.", ("Alice", "Bob", "Maya", "Ivan", "Rosa", "Paul")),
    "colors": ("These are paint labels.", None),
}
ORDERED_DOMAINS = frozenset(NATURAL) - {"cities", "people", "colors"}


def natural_family(family):
    rows = []
    for domain, (intro, items) in NATURAL.items():
        if domain == "years":
            items = tuple(str(1760 + 11 * family + j) for j in range(4))
        elif domain == "chapters":
            items = tuple(f"Chapter {11 + 4 * family + j}" for j in range(4))
        elif domain == "codes":
            items = tuple(f"code {31 + 4 * family + j}" for j in range(4))
        elif domain == "colors":
            items = tuple(COLOR_SETS[family].split())
        offset = family % (len(items) - 3)
        a, b, c, d = items[offset : offset + 4]
        pairs = ((a, c), (c, a), (c, c), (b, c), (b, d), (a, c), (None, c), (a, c))
        prefix = f"Entry {family + 1}. {intro} "
        for condition, (first, second) in zip(NATURAL_CONDITIONS, pairs, strict=True):
            marker, start = {
                "unordered": (" and ", "Mentions "),
                "wording": (" through ", "From "),
            }.get(condition, (" to ", "From "))
            text, spans = expression(prefix, first, second, marker, start)
            rows.append(
                record(
                    "discovery",
                    f"c2/natural/{family:02d}",
                    DATASET,
                    f"{domain}-{condition}",
                    text,
                    spans,
                    metadata={
                        "domain": domain,
                        "family_index": family,
                        "condition": condition,
                        "first": first,
                        "second": second,
                        "ordered": domain in ORDERED_DOMAINS,
                        "rank_delta": (
                            items.index(second) - items.index(first)
                            if first is not None and domain in ORDERED_DOMAINS
                            else None
                        ),
                    },
                )
            )
    return rows


def examples(seed):
    rng = random.Random(seed)
    for family in range(FAMILIES):
        yield family, context_family(family, rng), natural_family(family)
