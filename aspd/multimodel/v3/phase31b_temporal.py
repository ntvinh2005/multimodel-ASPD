"""Prospectively specified temporal source selection and year extraction."""

from __future__ import annotations

import re
from calendar import month_name
from collections import Counter, defaultdict
from datetime import date
from itertools import combinations, product
from random import Random

from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.phase3_temporal import FORMATS, NAMES, top_accuracy

PRIMARY = ("p1", "p2", "p3_entity", "p3_event")
DIAGNOSTIC = ("p1_three", "p3_single", "p3_repeat")
SPLITS = {"discovery": 12, "confirmation": 24}
RULE = {
    "primary_scoring": ["literal", "free"],
    "accuracy": 0.80,
    "every_stratum": 0.70,
    "query_pair": 0.75,
    "assignment_pair": 0.75,
    "reorder_pair": 0.75,
    "complete_p2": 0.50,
    "shortcut_ci_lower": "strictly positive paired family bootstrap, 95%",
    "family_weight": "uniform after averaging within each family",
    "free_limit": 24,
    "serial_hypotheses": ["p2", "p3_event", "p1"],
}
EVENTS = {
    "discovery": ("checked the inventory", "photographed the docket"),
    "confirmation": ("inspected the cabinet", "scanned the worksheet"),
}


def render_date(value, fmt):
    d = date.fromisoformat(value)
    if fmt == "iso":
        return value
    if fmt == "month_first":
        return f"{month_name[d.month]} {d.day}, {d.year}"
    return f"{d.day} {month_name[d.month]} {d.year}"


def family(split, index):
    rng = Random(910036 + 971 * list(SPLITS).index(split) + index)
    names = rng.sample(NAMES, 3)
    roles = list(product(range(2), repeat=2)) + [(2, 0)]
    dates = [
        date(y, m, d).isoformat()
        for y, m, d in zip(
            rng.sample(range(1981, 2050), 5),
            rng.sample(range(1, 13), 5),
            rng.sample(range(10, 29), 5),
            strict=True,
        )
    ]
    slots = dict(zip(roles, dates, strict=True))
    order = roles.copy()
    rng.shuffle(order)
    return names, order, slots


def generate(split, tasks):
    for i in range(SPLITS[split]):
        names, order, values = family(split, i)
        events = EVENTS[split]
        group = f"phase31b-{split}-{i:02}"
        for task in tasks:
            is_year = task.startswith("p3")
            roles = [
                key
                for key in order
                if (
                    (
                        key == (0, 0)
                        if task == "p3_single"
                        else (
                            key[1] == 0
                            if task in ("p1", "p1_three", "p3_entity", "p3_repeat")
                            else key[0] < 2
                        )
                    )
                    and (task == "p1_three" or key[0] < 2)
                )
            ]
            variants = [(f, "core") for f in FORMATS if len(roles) > 1 or f != "mixed"]
            fmt = FORMATS[i % len(FORMATS)]
            if task in PRIMARY:
                variants += [(fmt, "entity_swap"), (fmt, "reorder")]
                if task in ("p2", "p3_event"):
                    variants += [(fmt, "event_swap")]
            for fmt, variant in variants:
                record = {key: values[key] for key in roles}
                if variant == "entity_swap":
                    record = {(e, v): values[1 - e, v] for e, v in record}
                elif variant == "event_swap":
                    record = {(e, v): values[e, 1 - v] for e, v in record}
                if task == "p3_repeat":
                    record[1, 0] = values[0, 0][:4] + values[1, 0][4:]
                positions = roles[::-1] if variant == "reorder" else roles
                # Keep each record in the same rendering under the reorder control.
                spans, records = {}, []
                context = "The activities below were recorded separately.\n"
                for slot, (e, v) in enumerate(positions):
                    local_fmt = FORMATS[roles.index((e, v)) % 3] if fmt == "mixed" else fmt
                    stamp = render_date(record[e, v], local_fmt)
                    prefix = f"{names[e]} {events[v]} on "
                    start = len(context)
                    spans[f"source.{slot}.entity"] = (start, start + len(names[e]))
                    spans[f"source.{slot}.event"] = (
                        start + len(names[e]) + 1,
                        start + len(names[e]) + 1 + len(events[v]),
                    )
                    spans[f"source.{slot}.date"] = (
                        start + len(prefix),
                        start + len(prefix) + len(stamp),
                    )
                    context += f"{prefix}{stamp}.\n"
                    records.append(
                        {"entity": e, "event": v, "date": record[e, v], "format": local_fmt}
                    )
                context = context.rstrip()
                for e, v in sorted(roles):
                    if is_year:
                        start = "In which year did " if i % 2 == 0 else "What was the year when "
                        instruction = "Reply with exactly four digits giving only the year."
                    else:
                        start = (
                            "On what complete date did "
                            if i % 2 == 0
                            else "What was the full date when "
                        )
                        instruction = "Return the complete date, including day, month, and year."
                    subject, activity = names[e], events[v]
                    question = f"{start}{subject} {activity}? {instruction}"
                    query = len(context) + 2 + len(start)
                    row_spans = spans | {
                        "query.entity": (query, query + len(subject)),
                        "query.event": (
                            query + len(subject) + 1,
                            query + len(subject) + 1 + len(activity),
                        ),
                    }
                    selected = record[e, v]
                    answer = selected[:4] if is_year else selected
                    values_in_context = [r["date"][:4] if is_year else r["date"] for r in records]
                    options = sorted(set(values_in_context))
                    if task == "p3_single":
                        options = sorted({values[(0, 0)][:4], values[(1, 0)][:4]})
                    elif task == "p3_repeat":
                        options = sorted({answer, values[(0, 1)][:4]})
                    yield {
                        "id": f"{group}/{task}/{fmt}/{variant}/{e}{v}",
                        "family": group,
                        "split": split,
                        "task": task,
                        "variant": variant,
                        "format": fmt,
                        "entity": e,
                        "event": v,
                        "context": context,
                        "question": question,
                        "prompt": context + "\n\n" + question,
                        "prompt_prior": "No activity records were provided.\n\n" + question,
                        "spans": row_spans,
                        "records": records,
                        "source_slot": positions.index((e, v)),
                        "source_date": selected,
                        "options": options,
                        "answer": answer,
                        "is_year": is_year,
                    }


MONTHS = {s.casefold(): n for n, m in enumerate(list(month_name)[1:], 1) for s in (m, m[:3])} | {
    "sept": 9
}
WORD_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
DATE_PATTERNS = (
    (rf"(\d{{1,2}})(?:st|nd|rd|th)?[ -]+({WORD_MONTH})\.?[ ,\-]+(\d{{4}})", (3, 2, 1)),
    (rf"({WORD_MONTH})\.?[ -]+(\d{{1,2}})(?:st|nd|rd|th)?[ ,\-]+(\d{{4}})", (3, 1, 2)),
    (r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", (1, 2, 3)),
)


def parse_answer(raw):
    """Accept one unambiguous value even when a model adds prose or markup."""
    text = raw.strip()
    values, exact = set(), set()
    date_like = False
    for regex, indices in DATE_PATTERNS:
        for m in re.finditer(rf"(?<![\w/\-])(?:{regex})(?![\w/\-])", text, re.I):
            date_like = True
            year, month, day = (m.group(j) for j in indices)
            try:
                month = int(month) if month.isdigit() else MONTHS[month.casefold()]
                value = date(int(year), month, int(day)).isoformat()
            except ValueError:
                continue
            values.add(value)
            if m.group() == text:
                exact.add(value)
    for numeric in re.finditer(
        r"(?<![\w/\-])(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})(?![\w/\-])", text
    ):
        date_like = True
        first, second, year = map(int, numeric.groups())
        for month, day in ((first, second), (second, first)):
            try:
                value = date(year, month, day).isoformat()
            except ValueError:
                continue
            values.add(value)
            if numeric.group() == text:
                exact.add(value)
    if date_like and len(values) == 1:
        value = values.pop()
        return "date", value, value in exact
    if not date_like:
        years = set(re.findall(r"(?<!\w)\d{4}(?!\w)", text))
        if len(years) == 1:
            year = years.pop()
            return "year", year, text == year
    return None, None, False


def classify(row, raw):
    kind, value, strict = parse_answer(raw)
    if kind == "date":
        if value == row["source_date"]:
            return (
                not row["is_year"],
                strict and not row["is_year"],
                "correct_record_full_date" if row["is_year"] else "correct_date",
            )
        other = any(r["date"] == value for r in row["records"])
        return False, strict and not row["is_year"], "wrong_record" if other else "incorrect_date"
    if kind == "year" and row["is_year"]:
        count = sum(r["date"].startswith(value) for r in row["records"])
        if value == row["answer"]:
            return (
                True,
                strict,
                "correct_year_ambiguous_record" if count > 1 else "correct_record_and_year",
            )
        return False, strict, "wrong_record_year" if count else "incorrect_year"
    return False, False, "invalid_or_ambiguous"


def baselines(row, priors):
    keys = row["options"]
    right = keys.index(row["answer"])

    def value(record):
        return record["date"][:4] if row["is_year"] else record["date"]

    out = {"uniform": 1 / len(keys), "prior": top_accuracy(priors, right)}
    if len(row["records"]) > 1:
        out |= {
            "first": float(value(row["records"][0]) == row["answer"]),
            "last_nearest": float(value(row["records"][-1]) == row["answer"]),
        }
    if row["task"] in ("p2", "p3_event"):
        for role in ("entity", "event"):
            latest = next(r for r in reversed(row["records"]) if r[role] == row[role])
            out[f"{role}_only"] = float(value(latest) == row["answer"])
    return out


def summarize(rows):
    tables = {}
    for task in sorted({r["task"] for r in rows}):
        subset = [r for r in rows if r["task"] == task]
        core = [r for r in subset if r["variant"] == "core"]
        groups = defaultdict(list)
        index = {}
        for r in core:
            groups[r["family"], r["format"]].append(r)
            index[r["id"]] = r
        modes = {}
        for mode in ("literal", "free", "label"):

            def score(r, key=mode):
                return r[key]

            switch, variant_pairs = defaultdict(list), defaultdict(list)
            for (family, _), items in groups.items():
                for a, b in combinations(items, 2):
                    diffs = tuple(v for v in ("entity", "event") if a[v] != b[v])
                    if a["answer"] != b["answer"] and len(diffs) == 1:
                        switch[diffs[0]].append((family, min(score(a), score(b))))
            for r in subset:
                variant = r["variant"]
                if variant == "core":
                    continue
                clean = index[r["id"].replace(f"/{variant}/", "/core/")]
                variant_pairs[variant].append((r["family"], min(score(clean), score(r))))
            modes[mode] = {
                "accuracy": paired_bootstrap((r["family"], score(r)) for r in core),
                "complete": paired_bootstrap(
                    (family, float(all(score(r) == 1 for r in block)))
                    for (family, _), block in groups.items()
                ),
                "strata": {
                    k: paired_bootstrap(
                        (r["family"], score(r))
                        for r in core
                        if k in (r["format"], f"slot_{r['source_slot']}")
                    )
                    for k in sorted(
                        {r["format"] for r in core} | {f"slot_{r['source_slot']}" for r in core}
                    )
                },
                "switch": {k: paired_bootstrap(v) for k, v in switch.items()},
                "variant_pairs": {k: paired_bootstrap(v) for k, v in variant_pairs.items()},
                "shortcut_advantage": {
                    k: paired_bootstrap((r["family"], score(r) - r["baselines"][k]) for r in core)
                    for k in core[0]["baselines"]
                },
            }
        tables[task] = {
            "rows": len(subset),
            "core_rows": len(core),
            "errors": dict(Counter(r["category"] for r in core)),
            "compliance": paired_bootstrap((r["family"], r["compliance"]) for r in core),
            "modes": modes,
        }
    return tables


def failures(table, task, count):
    if table is None:
        return ["missing task"]
    problems = []
    for mode in RULE["primary_scoring"]:
        cell = table["modes"][mode]
        if cell["accuracy"]["n"] < count or cell["accuracy"]["mean"] < RULE["accuracy"]:
            problems.append(f"{mode}:accuracy_or_families")
        if any(v["mean"] < RULE["every_stratum"] for v in cell["strata"].values()):
            problems.append(f"{mode}:strata")
        required = {"entity", "event"} if task in ("p2", "p3_event") else {"entity"}
        if set(cell["switch"]) != required or any(
            v["mean"] < RULE["query_pair"] for v in cell["switch"].values()
        ):
            problems.append(f"{mode}:query_switch")
        pairs = cell["variant_pairs"]
        expected = {f"{key}_swap" for key in required} | {"reorder"}
        if set(pairs) != expected or any(
            v["mean"] < RULE["assignment_pair" if k != "reorder" else "reorder_pair"]
            for k, v in pairs.items()
        ):
            problems.append(f"{mode}:source_reassignment_or_order")
        if task == "p2" and cell["complete"]["mean"] < RULE["complete_p2"]:
            problems.append(f"{mode}:p2_complete_factorial")
        if any(v["ci95"][0] <= 0 for v in cell["shortcut_advantage"].values()):
            problems.append(f"{mode}:shortcut_comparison")
    return problems
