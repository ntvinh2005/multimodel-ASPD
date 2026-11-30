"""Frozen matched designs for Temporal Mechanism Discovery."""

from __future__ import annotations

import calendar
import random
from datetime import date

DATASET = "temporal-mechanism-discovery-v1"
FAMILIES = {
    "binding": "Semantic Role Binding",
    "format": "Date Format Invariance",
    "constraint": "Calendar Constraint Recognition",
    "interval": "Temporal Interval Representation",
    "chronology": "Chronological Reasoning",
    "routing": "Temporal Information Routing",
}
MONTHS = tuple(calendar.month_name)
FORMATS = (
    "day_month_year", "month_day_year", "iso", "numeric_dmy", "numeric_mdy",
    "abbreviated", "ordinal", "written",
)
FIELDS = ("day", "month", "year")
# Disjoint base dates, date components and surrounding template families between splits.
SCENES = {
    "discovery": (
        ("conference", "The conference was", "The secretary kept the agenda in a folder."),
        ("launch", "The launch was", "The journalists recorded the speakers' remarks."),
        ("hearing", "The hearing was", "The transcript included a statement from the clerk."),
        ("concert", "The concert was", "The band later donated the instruments to the town."),
        ("inspection", "The inspection took place", "The report also lists the items on loan."),
        ("departure", "The departure was", "The station staff returned the spare keys."),
    ),
    "heldout": (
        ("excavation", "Workers began excavating", "The foreman locked the equipment shed."),
        ("publication", "Copies of the bulletin appeared", "A binder contains the circulation figures."),
        ("drill", "The crew rehearsed an evacuation", "The engineer cleaned the emergency lamps."),
        ("installation", "The archivist installed the display", "Visitors used a separate entrance."),
        ("award", "The council presented the award", "An assistant cataloged the paper certificates."),
        ("reunion", "The alumni gathered", "The hosts arranged chairs near the windows."),
    ),
}
ORDINALS = {
    5: ("fifth", "th"), 8: ("eighth", "th"), 9: ("ninth", "th"),
    14: ("fourteenth", "th"), 17: ("seventeenth", "th"), 20: ("twentieth", "th"),
    23: ("twenty-third", "rd"), 24: ("twenty-fourth", "th"),
    26: ("twenty-sixth", "th"), 27: ("twenty-seventh", "th"),
    30: ("thirtieth", "th"), 31: ("thirty-first", "st"),
}
SEEDS = ("mid/1117", "mid/7417", "pre/1529", "mid/5789", "mid/3562")
LABELS = ("A", "B", "C")


def formatted(value: date, fmt: str) -> str:
    n, m, y = value.day, MONTHS[value.month], value.year
    if fmt == "day_month_year":
        return f"{n} {m} {y}"
    if fmt == "month_day_year":
        return f"{m} {n}, {y}"
    if fmt == "iso":
        return value.isoformat()
    if fmt == "numeric_dmy":
        return f"{n:02}/{value.month:02}/{y}"
    if fmt == "numeric_mdy":
        return f"{value.month:02}/{n:02}/{y}"
    if fmt == "abbreviated":
        return f"{n} {m[:3]} {y}"
    word, suffix = ORDINALS[n]
    return f"the {n}{suffix} of {m}, {y}" if fmt == "ordinal" else f"the {word} of {m}, {y}"


def record(split, group, family, condition, text, marked, *, question=None,
           alternatives=(), answer=None, rotation=0, metadata=None):
    """Fix the answer and source spans before tokenizer or model access."""
    spans = []
    for role, start, literal in marked:
        stop = start + len(literal)
        if text[start:stop] != literal or stop <= start:
            raise ValueError(f"invalid marked span {role} in {text!r}")
        spans.append({"role": role, "start": start, "stop": stop})
    options = {}
    expected = None
    if question:
        shift = rotation % len(alternatives)
        values = (*alternatives[shift:], *alternatives[:shift])
        if len(values) != len(set(values)) or answer not in values:
            raise ValueError("ambiguous behavior alternatives")
        options = dict(zip(LABELS[:len(values)], values, strict=True))
        expected = next(key for key, value in options.items() if value == answer)
        text += f"\n{question}\n" + "  ".join(f"{k}. {v}" for k, v in options.items()) + "\nAnswer:"
    return {
        "example_id": f"{group}/{condition}", "group_id": group, "split": split,
        "family": family, "condition": condition, "prompt": text, "spans": spans,
        "options": options, "expected": expected,
        "continuations": {key: f" {key}" for key in options},
        "metadata": metadata or {}, "source": "controlled_template",
    }


def span(text, role, literal, *, last=False):
    return role, (text.rindex(literal) if last else text.index(literal)), literal


def fields(value, other, field):
    return tuple(
        (MONTHS[d.month] if field == "month" else str(getattr(d, field)))
        for d in (value, other)
    )


def variants(family, split, i, group, scene, value):
    tag, opening, filler = scene
    n, m, y = value.day, MONTHS[value.month], value.year
    other_month = value.month % 12 + 1
    date_text = f"{n} {m} {y}"

    def row(condition, text, marked, **kwargs):
        return record(split, group, family, condition, text, marked,
                      rotation=i, **kwargs)

    if family == "binding":
        pre = "This note records a calendar date." if split == "discovery" else "The archivist is logging a date."
        code = "This note records a two-part inventory code." if split == "discovery" else "The archivist is logging an inventory label."
        day_n = 17 if n != 17 else 24
        patterns = {
            "general_month": f"{opening} in {m}.",
            "recurring_month": f"The {tag} happens every {m}.",
            "day_month": f"{opening} on {n} {m}.",
            "different_day": f"{opening} on {day_n} {m}.",
            "month_day": f"{opening} on {m} {n}.",
            "month_year": f"{opening} in {m} {y}.",
            "non_date_number": f"The file contains {n} copies of the {m} issue.",
            "proper_name": f"The witness's family name is {m}.",
            "same_surface_date": f"{pre} Entry: {n} {m}.",
            "same_surface_label": f"{code} Entry: {n} {m}.",
            "lexical_march": f"The group began to march after the {tag}.",
        }
        for condition, text in patterns.items():
            literal = "march" if condition == "lexical_march" else m
            # Proper nouns are defined as names before the marked token.
            yield row(condition, text, [span(text, "month_or_homograph", literal, last=True)],
                      metadata={"date": value.isoformat(), "template": tag})
    elif family == "format":
        field = FIELDS[i % 3]
        if split == "heldout":
            intro = {"numeric_dmy": "The register uses day/month/year. ", "numeric_mdy": "The register uses month/day/year. "}
            wrapper = f"The {tag} register lists"
        else:
            intro = {"numeric_dmy": "Date convention: day/month/year. ", "numeric_mdy": "Date convention: month/day/year. "}
            wrapper = f"The date of the {tag} was"
        changed = {"day": value.replace(day=17 if n != 17 else 24),
                   "month": value.replace(month=other_month, day=n),
                   "year": value.replace(year=y + 1)}
        for fmt, changed_field, candidate in [
            *((fmt, None, value) for fmt in FORMATS),
            *((f"changed_{key}", key, alt) for key, alt in changed.items()),
        ]:
            probe = changed_field or field
            alt = value if changed_field else changed[probe]
            label, distractor = fields(candidate, alt, probe)
            literal = formatted(candidate, "day_month_year" if changed_field else fmt)
            text = f"{intro.get(fmt, '')}{wrapper} {literal}. The date is now recorded."
            yield row(fmt, text, [span(text, "completed_date", literal)],
                      question=f"Which {probe} is recorded?", alternatives=(label, distractor),
                      answer=label, metadata={"date": candidate.isoformat(), "queried_field": probe, "template": tag})
    elif family == "constraint":
        a, b, c, d = ((2024, 2023, 1900, 2000) if split == "discovery" else (2016, 2017, 2100, 2400))
        cases = {
            "thirty_day_valid": (30, 4, y), "thirty_day_invalid": (31, 4, y),
            "long_month_valid": (31, 3, y), "long_month_adjacent": (30, 3, y),
            "feb_regular_valid": (28, 2, b), "feb_regular_invalid": (29, 2, b),
            "feb_leap_valid": (29, 2, a), "century_non_leap": (29, 2, c),
            "century_leap": (29, 2, d), "out_of_range": ((0 if i % 2 else 32), value.month, y),
            "numeric_control": (31, 4, y),
        }
        for condition, (day, month, year) in cases.items():
            literal = f"{day} {MONTHS[month]} {year}"
            stem = f"For the {tag}, the clerk entered" if split == "discovery" else f"The {tag} record shows"
            text = f"{stem} {literal}."
            q = "Is this entry a valid Gregorian date?"
            yes = 0 < day <= calendar.monthrange(year, month)[1]
            if condition == "numeric_control":
                text = f"For the {tag}, a crate label reads {literal}."
                q = "Does the label begin with a number greater than thirty?"
                yes = day > 30
            yield row(condition, text, [span(text, "completed_expression", literal)],
                      question=q, alternatives=("yes", "no"), answer="yes" if yes else "no",
                      metadata={"fields": [year, month, day], "calendar_valid": yes if condition != "numeric_control" else None, "template": tag})
    elif family == "interval":
        delta = (3, 7, 12, 19)[i % 4]
        start, end = y, y + delta
        noun = ("records", "excursions", "works", "survey")[i % 4]
        patterns = {
            "biography": (f"{tag.title()} organizer ({start}–{end}).", str(start), str(end), "year"),
            "year_interval": (f"The {noun} ran from {start} to {end}.", str(start), str(end), "year"),
            "same_duration": (f"An archive covers {start + 21} through {end + 21}.", str(start + 21), str(end + 21), "year"),
            "month_interval": (f"The {noun} ran from {m} to {MONTHS[other_month]}.", m, MONTHS[other_month], "month"),
            "day_interval": (f"The {noun} ran from 3 {m} to {n} {m}.", f"3 {m}", f"{n} {m}", "day"),
            "unordered": (f"The {noun} mention both {start} and {end}, with no start or end specified.", str(start), str(end), None),
            "numeric_range": (f"The {tag} inventory uses product IDs from {start} to {end}.", str(start), str(end), None),
            "single_year": (f"The {tag} occurred in {start}.", str(start), "", None),
            "reversed": (f"The proposed {tag} would start in {end} and end in {start}.", str(end), str(start), "reversed"),
        }
        for condition, (text, left, right, unit) in patterns.items():
            marked = [span(text, "first_mention", left)]
            if right:
                marked.append(span(text, "second_mention", right, last=True))
            kw = {}
            if unit == "year":
                probe = ("first", "last", "duration")[i % 3]
                q, choices, result = {
                    "first": ("What is the stated starting year?", (left, right), left),
                    "last": ("What is the stated ending year?", (left, right), right),
                    "duration": ("How many years elapsed? Subtract the start year from the end year.",
                                 (str(delta), str(delta + 1)), str(delta)),
                }[probe]
                kw = {"question": q, "alternatives": choices, "answer": result}
            yield row(condition, text, marked, metadata={"unit": unit, "template": tag}, **kw)
    elif family == "chronology":
        early = value
        later_month = value.replace(month=other_month, day=5)
        cases = {
            "compare_day": (early.replace(day=5), early),
            "compare_month": (early.replace(day=5), later_month),
            "compare_year": (early, early.replace(year=y + 1)),
            "compare_all_fields": (early, later_month.replace(year=y + 1)),
            "day_shortcut_fails": (early, early.replace(year=y + 1, day=5)),
            "same_date": (early, early),
            "year_boundary": (date(y, 12, 31), date(y + 1, 1, 1)),
            "presentation_reversed": (early.replace(day=5), early),
            "numeric_control": (early, early.replace(year=y + 1)),
        }
        for condition, (a, b) in cases.items():
            if a != b and (i // 3 + list(cases).index(condition)) % 2:
                a, b = b, a
            names = ("Event K", "Event T") if split == "discovery" else ("Notice L", "Notice R")
            x, z = formatted(a, "day_month_year"), formatted(b, "iso" if a == b else "month_day_year")
            q = "Which event occurred earlier, or are the dates identical?"
            if condition == "numeric_control":
                x, z, q = str(a.year), str(b.year), "Which item has the smaller reference number?"
            body = tuple(f"{name} was logged as {text}." for name, text in zip(names, (x, z), strict=True))
            text = f"Regarding the {tag}: " + " ".join(reversed(body) if condition == "presentation_reversed" else body)
            result = "same date" if a == b else names[0 if a < b else 1]
            # The numeric control uses years only, on pairs with unequal years.
            yield row(condition, text, [span(text, "first_entity_value", x), span(text, "second_entity_value", z)],
                      question=q, answer=result,
                      alternatives=(*names, "same date") if condition != "numeric_control" else names,
                      metadata={"dates": [a.isoformat(), b.isoformat()], "template": tag,
                                "day_order_conflict": a != b and ((a.day < b.day) != (a < b)) if a.day != b.day else False})
    else:
        other = value.replace(month=other_month, day=5, year=y + 1)
        for condition, later, distractor, field in (
            ("immediate_month", "", "", "month"), ("delayed_month", filler, "", "month"),
            ("long_delay", f"{filler} A reviewer read the report twice before filing it.", "", "month"),
            ("distractor_date", filler, f"A different event took place on {formatted(other, 'day_month_year')}.", "month"),
            ("distractor_month", filler, f"The report also mentions {MONTHS[other.month]} in passing.", "month"),
            ("two_entities", "", f"The second event took place on {formatted(other, 'day_month_year')}.", "month"),
            ("retrieve_day", filler, "", "day"), ("retrieve_year", filler, "", "year"),
            ("no_retrieval", filler, "", None),
        ):
            text = " ".join(filter(None, (f"{opening} on {date_text}.", later, distractor)))
            marks = [span(text, "source_month", m), span(text, "source_date", date_text)]
            if distractor:
                marks.append(span(text, "distractor_end", distractor[:-1]))
            kw = {}
            if field:
                label, contrast = fields(value, other, field)
                # Use a distinct day contrast even for a source date on the fifth.
                if label == contrast:
                    contrast = "20"
                kw = {"question": f"Which {field} belongs to the first event?",
                      "alternatives": (label, contrast), "answer": label}
            elif condition == "no_retrieval":
                # Same-length answer format with a question not requiring the date.
                kw = {"question": "Was there an event?", "alternatives": ("yes", "no"), "answer": "yes"}
            yield row(condition, text, marks, metadata={"date": value.isoformat(), "queried_field": field, "template": tag}, **kw)


def generate(seed: int, groups_per_split: int):
    if groups_per_split < 1 or groups_per_split > 24:
        raise ValueError("Temporal v1 supports 1–24 matched groups per subset and split")
    rng = random.Random(seed)
    seen = set()
    for split, scenes in SCENES.items():
        years = (1982, 1986, 1992, 1996) if split == "discovery" else (2004, 2008, 2012, 2020)
        months = (2, 3, 7, 8, 9, 11) if split == "discovery" else (1, 4, 5, 6, 10, 12)
        # All dates and single-field substitutions must retain valid days.
        dates = [date(y, m, n) for y in years for m in months for n in (8, 9, 14, 17, 20, 23, 24, 26, 27)]
        for family in FAMILIES:
            for i, value in enumerate(rng.sample(dates, groups_per_split)):
                scene = scenes[(i + list(FAMILIES).index(family)) % len(scenes)]
                group = f"{split}/{family}/{i:03d}"
                rows = list(variants(family, split, i, group, scene, value))
                if len({x["condition"] for x in rows}) != len(rows):
                    raise ValueError(f"duplicate conditions in {group}")
                # Keep any disambiguating record identifier fixed across the matched group.
                if any(row["prompt"] in seen for row in rows):
                    serial = 100 + i + 30 * list(FAMILIES).index(family) + 300 * (split == "heldout")
                    prefix = f"Record {serial}. "
                    for row in rows:
                        row["prompt"] = prefix + row["prompt"]
                        for mark in row["spans"]:
                            mark["start"] += len(prefix)
                            mark["stop"] += len(prefix)
                for row in rows:
                    if row["prompt"] in seen:
                        raise ValueError(f"duplicate prompt in {group}")
                    seen.add(row["prompt"])
                yield rows
