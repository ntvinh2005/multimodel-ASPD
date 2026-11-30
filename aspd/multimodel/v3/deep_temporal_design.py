"""T2 controlled reference dates and signed offsets."""

from __future__ import annotations

import calendar
from datetime import date, timedelta

from aspd.multimodel.v3.deep_temporal import Context, cases

EXPERIMENT = "t2-reference-frames-v2"
TEMPLATES = {
    "discovery": (
        ("The reference date is ", ". Move ", " days "),
        ("Begin at ", ". Count ", " calendar days "),
    ),
    "heldout": (
        (
            "The expedition's starting date reads ",
            ". Move along the timeline by ",
            " calendar days going ",
        ),
        ("The event schedule uses this reference: ", ". Shift by ", " calendar days "),
        ("Use the following base date: ", ". Step ", " calendar days "),
        (
            "The journal gives a reference date of ",
            ". Traverse ",
            " calendar days in the direction ",
        ),
    ),
}

QUESTIONS = {
    "target": "What is the resulting date?",
    "reference": "What date was given as the reference?",
    "offset": "How many days does the instruction move?",
    "direction": "In which direction does the instruction move?",
}


def fmt(x, style):
    return x.isoformat() if style == "iso" else f"{x.day} {calendar.month_name[x.month]} {x.year}"


def context(parts):
    text = ""
    spans = {}
    for role, part in parts:
        if role is not None:
            spans[role] = len(text), len(text) + len(part)
        text += part
    return Context(text, spans)


def relatives(template, reference, offset, style):
    lead, verb, bridge = template
    return context(
        (
            (None, lead),
            ("reference", fmt(reference, style)),
            (None, verb),
            ("offset", str(abs(offset))),
            (None, bridge),
            ("direction", "forward" if offset > 0 else "backward"),
        )
    )


def families(split):
    if split == "discovery":
        year, count = 1990, 10
    elif split == "heldout":
        year, count = 2075, 24
    else:
        raise ValueError(f"unknown split {split}")
    for i in range(count):
        # Use disjoint dates with some within-month support in both directions.
        base = date(year + i, 1 + i % 12, 10 + i % 4)
        other = base + timedelta(days=5)
        direction = -1 if i % 2 else 1
        offsets = (direction * (1 + i % 3), direction * (7 + i % 3))
        yield f"t2-{split}-{i:02d}", i, (base, other), offsets


def cells(references, offsets):
    return [
        (label, ref, off, ref + timedelta(days=off))
        for label, ref, off in (
            ("base", references[0], offsets[0]),
            ("reference_only", references[1], offsets[0]),
            ("offset_only", references[0], offsets[1]),
            ("joint", references[1], offsets[1]),
        )
    ]


def generate(split):
    for family, i, refs, offsets in families(split):
        template = TEMPLATES[split][i % len(TEMPLATES[split])]
        factorial = cells(refs, offsets)
        _, r0, o0, t0 = factorial[0]
        equivalent_off = -o0
        equivalent_ref = t0 - timedelta(days=equivalent_off)
        if len({t for _, _, _, t in factorial}) != 4 or factorial[-1][-1] in refs:
            raise ValueError("recombination must yield four different target dates")
        for style in ("words", "iso"):
            for j, (label, r, o, t) in enumerate(
                [*factorial, ("equivalent_target", equivalent_ref, equivalent_off, t0)]
            ):
                c = relatives(template, r, o, style)
                if t.month != r.month or t.year != r.year or fmt(t, style) in c.text:
                    raise ValueError("relative input leaks target or crosses a pilot boundary")
                meta = {
                    "reference": r.isoformat(),
                    "offset": o,
                    "target": t.isoformat(),
                    "format": style,
                    "cell": label,
                    "domain": "calendar",
                    "form": "relative",
                    "fit_eligible": label != "joint",
                    "template": i % len(TEMPLATES[split]),
                }
                direction = "forward" if o > 0 else "backward"
                opposite = "backward" if o > 0 else "forward"
                yield from cases(
                    EXPERIMENT,
                    split,
                    family,
                    f"relative-{label}-{style}",
                    c,
                    "direction",
                    QUESTIONS["direction"],
                    direction,
                    opposite,
                    meta,
                    reverse=(i + j) % 2 == 0,
                )
                lead = (
                    "The target date is "
                    if split == "discovery"
                    else "The archival record places the resulting event on "
                )
                explicit = context(((None, lead), ("target", fmt(t, style))))
                for sign in (-1, 1):
                    step = timedelta(days=sign)
                    alternatives = (
                        ("target", fmt(t, style), fmt(t + step, style)),
                        ("reference", fmt(r, style), fmt(r + step, style)),
                        ("offset", str(abs(o)), str(abs(o) + sign)),
                    )
                    controlled = {**meta, "foil_delta": sign}
                    for op, a, b in alternatives:
                        yield from cases(
                            EXPERIMENT,
                            split,
                            family,
                            f"relative-{label}-{style}-foil{sign:+d}",
                            c,
                            op,
                            QUESTIONS[op],
                            a,
                            b,
                            controlled,
                            reverse=(i + j) % 2 == 0,
                        )
                    yield from cases(
                        EXPERIMENT,
                        split,
                        family,
                        f"absolute-{label}-{style}-foil{sign:+d}",
                        explicit,
                        "target",
                        "What is the stated target date?",
                        fmt(t, style),
                        fmt(t + step, style),
                        {**controlled, "form": "absolute"},
                        reverse=(i + j) % 2 == 0,
                    )
        for j, (label, ref, off, target) in enumerate(factorial):
            sign = "+" if off > 0 else "-"
            c = context(
                (
                    (None, "Evaluate the integer operation "),
                    ("reference", str(ref.day)),
                    (None, " "),
                    ("direction", sign),
                    (None, " "),
                    ("offset", str(abs(off))),
                )
            )
            yield from cases(
                EXPERIMENT,
                split,
                family,
                f"integer-{label}",
                c,
                "integer_arithmetic",
                "What is the resulting integer?",
                str(target.day),
                str(target.day + (1 if (i // 2 + j) % 2 == 0 else -1)),
                {
                    "domain": "integer",
                    "cell": label,
                    "reference": ref.day,
                    "offset": off,
                    "target": target.day,
                    "fit_eligible": label != "joint",
                },
                reverse=(i + j) % 2 == 0,
            )
            code = context(
                (
                    (None, "Copy both fields of this non-arithmetic product code "),
                    ("reference", str(ref.day)),
                    (None, sign),
                    ("offset", str(abs(off))),
                )
            )
            yield from cases(
                EXPERIMENT,
                split,
                family,
                f"code-{label}",
                code,
                "identifier",
                "What is the exact product code?",
                f"{ref.day}{sign}{abs(off)}",
                f"{target.day}{sign}{abs(off)}",
                {
                    "domain": "identifier",
                    "cell": label,
                    "reference": ref.day,
                    "offset": off,
                    "fit_eligible": label != "joint",
                },
                reverse=(i + j) % 2 == 0,
            )


def signatures(split):
    return {
        family: [(a.isoformat(), o) for _, a, o, _ in cells(refs, offs)]
        for family, _, refs, offs in families(split)
    }


CONTROLLED_CONTRASTS = {
    "same_reference": ["base", "offset_only"],
    "same_offset": ["base", "reference_only"],
    "same_target": ["base", "equivalent_target"],
    "recombination": ["base", "reference_only", "offset_only", "joint"],
    "interchange": ["relative", "absolute"],
}


def fitting_rows(rows):
    """Keep joint outcomes and all confirmation cases outside discovery fitting."""
    return [r for r in rows if r["split"] == "discovery" and r["metadata"]["fit_eligible"]]
