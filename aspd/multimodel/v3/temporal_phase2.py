"""Matched Temporal Phase 2 prompts with a fresh confirmation split."""

from __future__ import annotations

import random
from datetime import date

from aspd.multimodel.v3.temporal import FORMATS, MONTHS, fields, formatted, record, span
from aspd.multimodel.v3.temporal import SEEDS as PHASE1_SEEDS

DATASET = "temporal-mechanism-discovery-phase2-v1"
FAMILIES = {
    "routing": "Context-dependent Routing",
    "interval": "Generalized Interval Representation",
    "format": "Abstract Representation Formation",
}
SEEDS = (*PHASE1_SEEDS, "mid/4783", "mid/4089")
SMOKE_GRAPHS = {("routing", "role_calendar"), ("routing", "role_warehouse")}
# Scene vocabulary and template frames are disjoint from Phase 1 and between splits.
SCENES = {
    "discovery": (" observatory", " harbor", " laboratory", " depot", " gallery", " studio"),
    "heldout": (" conservatory", " ferry", " clinic", " reservoir", " archive wing", " workshop"),
}
ROLES = {"calendar": "a calendar date", "warehouse": "a warehouse identifier",
         "document": "a document label", "code": "an arbitrary two-field code",
         "surname": "a quantity followed by a person's surname"}


def annotate(text, expression, marks):
    start = text.index(expression)
    return [(key, start + a, expression[a:b]) for key, a, b in marks]


def routing(split, i, place, value, emit):
    n, m = str(value.day), MONTHS[value.month]
    other_m, other_d = MONTHS[value.month % 12 + 1], str(value.day + 1)
    common = f"{n} {m}"

    def row(condition, role, expr, fields_, probes, *, lag="short", distractor=False):
        head = (
            f"The{place} register defines its entry as {ROLES[role]}. The value is "
            if split == "discovery" else
            f"At the{place}, the operator classifies this value as {ROLES[role]}. The value is "
        )
        source = head + expr
        text = source + "."
        if lag == "long":
            text += (" A supervisor copied the rest of the report. The envelope went into a separate cabinet."
                     if split == "discovery" else
                     " The team closed the log, checked the empty shelf and returned their tools to reception.")
        if distractor:
            text += f" A different entry records {other_d} {other_m}."
        expected, alternative = fields_[probes]
        marks = [span(source, "source", expr)]
        if condition != "month_only":
            marks.append(span(source, "field_one", expr.split()[0], last=True))
        question = f"What was the {'first' if probes == 0 else 'second'} field of the original entry?"
        if condition == "month_only":
            question = "What month was named in the original entry?"
        return emit(condition, text, marks, question=question,
                    alternatives=(expected, alternative), answer=expected,
                    metadata={"role": role, "expression": expr, "delay": lag, "distractor": distractor,
                              "field": probes + 1})
    for role in ROLES:
        yield row("role_" + role, role, common, ((n, other_d), (m, other_m)), 1)
    variants = {
        "month_changed": ("code", f"{n} {other_m}", ((n, other_d), (other_m, m))),
        "number_changed": ("code", f"{other_d} {m}", ((other_d, n), (m, other_m))),
        "field_order_reversed": ("code", f"{m} {n}", ((m, other_m), (n, other_d))),
        "location": ("code", f"{n} London", ((n, other_d), ("London", "Oslo"))),
        "person": ("code", f"{n} Alice", ((n, other_d), ("Alice", "Ruth"))),
        "label": ("code", f"{n} Silver", ((n, other_d), ("Silver", "Gold"))),
        "month_only": ("calendar", f"in {m}", (("in", "on"), (m, other_m))),
    }
    for key, (role, expr, answers) in variants.items():
        yield row(key, role, expr, answers, 1)
    for role in ("calendar", "warehouse"):
        for lag, probe, distractor in (("short", 0, False), ("long", 1, False), ("long", 1, True)):
            key = f"{role}_{lag}_field_{probe+1}" + ("_distractor" if distractor else "")
            yield row(key, role, common, ((n, other_d), (m, other_m)), probe,
                      lag=lag, distractor=distractor)


def interval(split, i, place, value, emit):
    a, b = (value.year, value.year + (2 + i % 7))
    domains = (
        ("temporal", f"The{place} project was active"),
        ("product", f"The{place} product codes were assigned"),
        ("price", f"The{place} listed prices in dollars"),
        ("numeric", f"The{place} machine accepted integer settings"),
        ("distance", f"The{place} route was measured at kilometre markers"),
    )
    if split == "heldout":
        domains = tuple((d, s.replace("The", "Records indicate that the", 1)) for d, s in domains)
    cases = [(f"domain_{name}", name, pre, a, b, "from_to") for name, pre in domains]
    standard = domains[3][1]
    cases += [
        ("between", "numeric", standard, a, b, "between"),
        ("dash", "numeric", standard, a, b, "dash"),
        ("labeled_bounds", "numeric", standard, a, b, "bounds"),
        ("same_width", "numeric", standard, a + 17, b + 17, "from_to"),
        ("different_end", "numeric", standard, a, b + 5, "from_to"),
        ("different_start", "numeric", standard, a - 3, b, "from_to"),
        ("reversed", "numeric", standard, b, a, "from_to"),
        ("equal", "numeric", standard, a, a, "from_to"),
        ("unrelated", "numeric", standard, a, b, "mentions"),
        ("long_gap", "numeric", standard, a, b, "long"),
        ("realistic_price", "price", domains[2][1], 20 + i, 28 + i, "from_to"),
        ("realistic_distance", "distance", domains[4][1], 8 + i, 21 + i, "from_to"),
    ]
    for cond, domain, pre, low, high, style in cases:
        left, right = str(low), str(high)
        literal, separator = {
            "from_to": (f"from {left} to {right}", " to"),
            "between": (f"between {left} and {right}", " and"),
            "dash": (f"in the range {left}–{right}", "–"),
            "bounds": (f"with first bound {left} and second bound {right}", "second bound"),
            "mentions": (f"and mentioned {left} and {right} separately", " and"),
            "long": (f"from {left} at the first boundary noted in the clerk's revised report to {right}", " to"),
        }[style]
        text = f"{pre} {literal}."
        left_at, right_at = literal.index(left), literal.rindex(right)
        sep_at = literal.index(separator, left_at + len(left))
        marks = annotate(text, literal, (
            ("first_endpoint", left_at, left_at + len(left)),
            ("separator", sep_at, sep_at + len(separator)),
            ("second_endpoint", right_at, right_at + len(right)),
        ))
        probes = (
            ("first endpoint", left), ("second endpoint", right),
            ("lower bound", str(min(low, high))), ("upper bound", str(max(low, high))),
            ("width", str(abs(high - low))), ("width", str(abs(high - low))),
        )
        probe, answer = probes[i % len(probes)]
        if cond == "unrelated":
            probe, answer = "first number mentioned", left
        if probe == "width":
            q = ("How many years elapsed? Subtract the lower year from the higher year."
                 if domain == "temporal" else "What is the width? Subtract the lower endpoint from the higher endpoint.")
        else:
            q = f"What was the {probe}?"
        alt = right if answer == left and right != left else left if answer == right and left != right else str(int(answer) + 1)
        yield emit(cond, text, marks, question=q, alternatives=(answer, alt), answer=answer,
                   metadata={"domain": domain, "endpoints": [low, high], "marker": style, "probe": probe})


def format_cases(split, i, place, value, emit):
    field = ("day", "month", "year")[i % 3]
    changed = {"day": value.replace(day=17 if value.day != 17 else 24),
               "month": value.replace(month=value.month % 12 + 1), "year": value.replace(year=value.year + 1)}
    base_format = "day_month_year"
    variations = [(f"same_date_{fmt}", value, fmt, False) for fmt in FORMATS]
    variations.append(("independent_same_date_format", value, base_format, True))
    for key, other in changed.items():
        variations.extend(((f"changed_{key}_same_format", other, base_format, False),
                           (f"changed_{key}_other_format", other, "iso", False)))
    for name, item, fmt, independent in variations:
        base = (f"A technician at the{place} copied the date" if split == "discovery"
                else f"Staff in the{place} filed a report dated")
        if independent:
            base = (f"A backup copy from the{place} confirms the date" if split == "discovery"
                    else f"The{place} receipt verifies the date")
        if fmt in ("numeric_dmy", "numeric_mdy"):
            convention = "day/month/year" if fmt == "numeric_dmy" else "month/day/year"
            base = f"Use {convention} for numbers. " + base
        literal = formatted(item, fmt)
        suffix = " The entry is complete"
        text = f"{base} {literal}.{suffix}."
        ref = changed[field] if item == value else value
        correct, contrast = fields(item, ref, field)
        if correct == contrast:
            _, contrast = fields(item, changed[field], field)
        marked = [span(text, "completed_date", literal), span(text, "standard_suffix", suffix)]
        yield emit(name, text, marked, question=f"What {field} does the date specify?",
                   alternatives=(correct, contrast), answer=correct,
                   metadata={"date": item.isoformat(), "format": fmt, "field": field,
                             "independent_context": independent})


def group_emitter(split, group, family, place, index):
    intro = f"Entry {130 + index + (100 if split == 'heldout' else 0)}. "
    rotation = index + (index // 6 if family == "interval" else 0)

    def emit(condition, text, marks, *, metadata, **kwargs):
        return record(split, group, family, condition, intro + text,
                      [(role, at + len(intro), literal) for role, at, literal in marks],
                      metadata={**metadata, "template": place.strip()}, rotation=rotation, **kwargs)

    return emit

def generate(seed, groups_per_split):
    if not 1 <= groups_per_split <= 24:
        raise ValueError("Phase 2 expects 1–24 matched groups per subset and split")
    rng = random.Random(seed)
    used = set()
    for split, places in SCENES.items():
        years = range(1961, 1980) if split == "discovery" else range(2041, 2060)
        months = (2, 3, 6, 8, 9, 11) if split == "discovery" else (1, 4, 5, 7, 10, 12)
        dates = [date(year, month, day) for year in years for month in months for day in (8, 14, 17, 20, 23, 24)]
        for family, method in (("routing", routing), ("interval", interval), ("format", format_cases)):
            # Leave multiple base dates for every scene, with no reused day/month within routing.
            eligible = [d for d in dates if family != "format" or d.month != 5]
            choices = rng.sample(eligible, len(eligible))
            if family == "routing":
                distinct = {}
                for value in choices:
                    distinct.setdefault((value.month, value.day), value)
                choices = list(distinct.values())
            for i, value in enumerate(choices[:groups_per_split]):
                place = places[i % len(places)]
                group = f"{split}/{family}/{i:03d}"

                emit = group_emitter(split, group, family, place, i)
                rows = list(method(split, i, place, value, emit))
                for row in rows:
                    if row["prompt"] in used:
                        raise ValueError(f"duplicate Phase 2 prompt {row['example_id']}")
                    used.add(row["prompt"])
                yield rows
