"""T1 controlled inclusive Gregorian periods."""

from __future__ import annotations

import calendar
from datetime import date, timedelta

from aspd.multimodel.v3.deep_temporal import Context, cases

EXPERIMENT = "t1-implicit-intervals-v2"
DAY = timedelta(days=1)

TEMPLATES = {
    "discovery": (
        ("The register lists the reporting period as ", "For this Gregorian period,"),
        (
            "The records officer gives the calendar period as ",
            "Using inclusive Gregorian calendar days,",
        ),
    ),
    "heldout": (
        (
            "The museum assigns the following calendar coverage to the exhibit: ",
            "Consider the stated period in the Gregorian calendar.",
        ),
        ("The inspection log records this calendar period: ", "Treat both endpoints as included."),
        (
            "The archive indexes the collection under this calendar period: ",
            "Use inclusive Gregorian dates.",
        ),
        (
            "The vessel's report covers the calendar period ",
            "Answer for that inclusive Gregorian interval.",
        ),
    ),
}

QUESTIONS = {
    "start": "What is the first calendar day?",
    "end": "What is the last calendar day?",
    "duration": "How many calendar days does the period include?",
}


def month_interval(year, month):
    return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])


def spans_text(prefix, parts):
    text = prefix
    spans = {}
    for role, part in parts:
        if role is not None:
            spans[role] = len(text), len(text) + len(part)
        text += part
    return Context(text, spans)


def fmt(value, style):
    return (
        value.isoformat()
        if style == "iso"
        else f"{value.day} {calendar.month_name[value.month]} {value.year}"
    )


def interval_context(lead, kind, a, b, style):
    if kind in ("implicit_month", "product"):
        if style == "iso":
            return spans_text(
                lead, (("year", str(a.year)), (None, "-"), ("month", f"{a.month:02d}"))
            )
        return spans_text(
            lead, (("month", calendar.month_name[a.month]), (None, " "), ("year", str(a.year)))
        )
    if kind == "implicit_year":
        return spans_text(lead, (("year", str(a.year)),))
    if a == b and kind != "explicit_interval":
        return spans_text(lead, (("day", fmt(a, style)),))
    return spans_text(lead, (("start", fmt(a, style)), (None, " through "), ("end", fmt(b, style))))


def families(split):
    if split == "discovery":
        months = (1, 2, 2, 3, 4, 6, 8, 10, 11, 12)
        years = (1991, 1992, 1993, 1995, 1997, 1999, 2001, 2003, 2005, 2007)
    elif split == "heldout":
        months = tuple(range(1, 13)) * 2
        years = tuple(2075 + i for i in range(24))
        years = (*years[:1], 2076, *years[2:13], 2099, *years[14:])
    else:
        raise ValueError(f"unknown split {split}")
    for i, (year, month) in enumerate(zip(years, months, strict=True)):
        yield f"t1-{split}-{i:02d}", i, year, month


def generate(split):
    for family, i, year, month in families(split):
        source, finish = month_interval(year, month)
        early, late = source.replace(day=10), finish - timedelta(days=3)
        lead, qlead = TEMPLATES[split][i % len(TEMPLATES[split])]
        shifted = timedelta(days=40)
        foil_step = DAY if i % 2 == 0 else -DAY
        alt_month = 4 if month != 4 else 3
        month2 = month_interval(year, alt_month)
        variants = (
            ("implicit_month", "implicit_month", source, finish, "month"),
            ("explicit_base", "explicit_interval", source, finish, "interval"),
            ("explicit_start_edit", "explicit_interval", early, finish, "interval"),
            ("explicit_end_edit", "explicit_interval", source, late, "interval"),
            ("explicit_joint_edit", "explicit_interval", early, late, "interval"),
            (
                "same_duration_elsewhere",
                "explicit_interval",
                source + shifted,
                finish + shifted,
                "interval",
            ),
            ("day_at_start", "day", source, source, "day"),
            ("day_at_end", "day", finish, finish, "day"),
            ("explicit_day", "explicit_interval", source, source, "day"),
            ("explicit_year", "explicit_interval", date(year, 1, 1), date(year, 12, 31), "year"),
            ("other_month", "implicit_month", *month2, "month"),
            ("year", "implicit_year", date(year, 1, 1), date(year, 12, 31), "year"),
            ("january", "implicit_month", *month_interval(year, 1), "month"),
            ("december", "implicit_month", *month_interval(year, 12), "month"),
        )
        for style in ("words", "iso"):
            for j, (name, kind, a, b, granularity) in enumerate(variants):
                context = interval_context(lead, kind, a, b, style)
                duration = (b - a).days + 1
                contained = i % 2 == 0
                day = a + timedelta(days=(b - a).days // 2) if contained else b + DAY
                meta = {
                    "interval": [a.isoformat(), b.isoformat()],
                    "duration": duration,
                    "granularity": granularity,
                    "format": style,
                    "form": kind,
                    "template": i % len(TEMPLATES[split]),
                    "probe_day": day.isoformat(),
                    "factorial": name.removeprefix("explicit_")
                    if name.startswith("explicit_")
                    else None,
                }
                for op, answer, foil in (
                    ("start", fmt(a, style), fmt(a + foil_step, style)),
                    ("end", fmt(b, style), fmt(b - foil_step, style)),
                    (
                        "duration",
                        str(duration),
                        str(duration + 1 if i % 2 == 0 else duration - 1),
                    ),
                    ("contains", "yes" if contained else "no", "no" if contained else "yes"),
                ):
                    q = (
                        f"Does {fmt(day, style)} fall within the stated period?"
                        if op == "contains"
                        else QUESTIONS[op]
                    )
                    yield from cases(
                        EXPERIMENT,
                        split,
                        family,
                        f"{name}-{style}",
                        context,
                        op,
                        f"{qlead} {q}",
                        answer,
                        foil,
                        meta,
                        reverse=(i + j) % 2 == 0,
                    )
                if name == "implicit_month" or name in (
                    "explicit_base",
                    "explicit_start_edit",
                    "explicit_end_edit",
                    "explicit_joint_edit",
                ):
                    for role, probe in (("start", source + 4 * DAY), ("end", finish - DAY)):
                        included = a <= probe <= b
                        yield from cases(
                            EXPERIMENT,
                            split,
                            family,
                            f"{name}-{style}",
                            context,
                            f"contains_{role}_probe",
                            f"{qlead} Does {fmt(probe, style)} fall within the stated period?",
                            "yes" if included else "no",
                            "no" if included else "yes",
                            {**meta, "probe_day": probe.isoformat()},
                            reverse=(i + j) % 2 == 0,
                        )
                if name == "implicit_month":
                    control = interval_context(
                        "The non-calendar product label is ", "product", a, b, style
                    )
                    for variant, c, answer, foil in (
                        ("calendar_semantics", context, "yes", "no"),
                        ("product_label", control, "no", "yes"),
                    ):
                        yield from cases(
                            EXPERIMENT,
                            split,
                            family,
                            f"{variant}-{style}",
                            c,
                            "calendar_domain",
                            "Does the statement specify a calendar period?",
                            answer,
                            foil,
                            {**meta, "domain": variant},
                            reverse=i % 2 == 0,
                        )
        lo = 21 + i
        size = (finish - source).days + 1
        hi = lo + size - 1
        c = spans_text(
            "The integer serial numbers run from ",
            (("start", str(lo)), (None, " through "), ("end", str(hi))),
        )
        yield from cases(
            EXPERIMENT,
            split,
            family,
            "numeric-range",
            c,
            "integer_range",
            "How many distinct integers are in this inclusive range?",
            str(size),
            str(size + (1 if i % 2 == 0 else -1)),
            {"domain": "integer-range", "bounds": [lo, hi], "duration": size},
            reverse=i % 2 == 0,
        )


def signatures(split):
    # Reserve the underlying month-year as a unit. All related variants remain in its family.
    return {family: [(year, month)] for family, _, year, month in families(split)}


CONTROLLED_CONTRASTS = {
    "implicit_explicit": ["implicit_month", "explicit_base"],
    "single_day_form": ["day_at_start", "explicit_day"],
    "year_form": ["year", "explicit_year"],
    "shared_containment_queries": ["contains_start_probe", "contains_end_probe"],
    "preserve_end": ["explicit_base", "explicit_start_edit"],
    "preserve_start": ["explicit_base", "explicit_end_edit"],
    "joint": ["explicit_base", "explicit_joint_edit"],
    "same_duration": ["explicit_base", "same_duration_elsewhere"],
    "same_start_different_granularity": ["implicit_month", "day_at_start"],
    "same_end_different_granularity": ["implicit_month", "day_at_end"],
}
