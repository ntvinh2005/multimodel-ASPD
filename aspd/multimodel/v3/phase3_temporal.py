"""Factorial, behavior-first temporal retrieval benchmark."""

from __future__ import annotations

import re
from calendar import month_name
from collections import Counter, defaultdict
from itertools import product
from random import Random

from aspd.multimodel.v3.deep_temporal import paired_bootstrap

FIELDS = ("day", "month", "year")
FORMATS = ("day_first", "month_first", "iso", "mixed")
SPLITS = {"discovery": 12, "behavior_confirmation": 24, "circuit_confirmation": 24, "transfer": 24}
LEVELS = (1, 2, 3, 4, 5)
LABELS = "ABCD"
NAMES = "Alice Bob Carla Daniel Elena Felix Grace Henry Iris Jonah Keira Liam Maya Noah Olivia Peter Quinn Rosa Simon Tessa Umar Vera Wendy Xavier Yara Zoe".split()
EVENT_STYLES = (
    (("checked the ledger", "reviewed the map"), ("inspected the register", "examined the list")),
    (("signed the roster", "copied the memo"), ("initialed the log", "transcribed the notice")),
    (("filed the invoice", "photographed the badge"), ("archived the receipt", "scanned the card")),
    (("opened the packet", "read the bulletin"), ("unsealed the parcel", "consulted the circular")),
)
CRITERIA = {
    "primary": ["literal", "free"],
    "min_accuracy": 0.80,
    "min_core_stratum": 0.70,
    "min_complete_factorial": 0.50,
    "min_counterfactual_pairs": 0.75,
    "min_matched_assignment": 0.70,
    "confidence": "paired family bootstrap, lower bound > 0",
    "diagnostic": ["label", "length_normalized", "copy_label", "absolute_date_label"],
}


def _render_date(date, fmt):
    day, month, year = date
    parts = {"day": str(day), "month": month_name[month], "year": str(year)}
    if fmt == "iso":
        parts["month"] = f"{month:02d}"
        order, separators = ("year", "month", "day"), ("-", "-")
    elif fmt == "month_first":
        order, separators = ("month", "day", "year"), (" ", ", ")
    else:
        order, separators = FIELDS, (" ", " ")
    text = ""
    spans = {}
    for i, field in enumerate(order):
        if i:
            text += separators[i - 1]
        begin = len(text)
        text += parts[field]
        spans[field] = (begin, len(text))
    return text, spans


def _value(date, field):
    return month_name[date[1]] if field == "month" else str(date[FIELDS.index(field)])


def _source(records, entities, events, fmt, style, longer=False):
    text = (
        "The desk keeps unrelated activity records. The entries are copied below in their original order.\n"
        if longer
        else "Here are the records.\n"
    )
    spans = {}
    for slot, (entity, event, date) in enumerate(records):
        name, action = entities[entity], events[event]
        date_text, fields = _render_date(date, FORMATS[slot % 3] if fmt == "mixed" else fmt)
        parts = [(name, "entity"), (action, "event"), (date_text, "date")]
        if style:
            parts = [parts[2], parts[0], parts[1]]
            joins = (" — ", " ")
        else:
            joins = (" ", " on ")
        for i, (word, label) in enumerate(parts):
            if i:
                text += joins[i - 1]
            start = len(text)
            text += word
            spans[f"source.{slot}.{label}"] = (start, len(text))
            if label == "date":
                spans.update(
                    {f"source.{slot}.{k}": (start + a, start + b) for k, (a, b) in fields.items()}
                )
        text += ".\n"
    return text.rstrip(), spans


def _query(entity, event, field, entities, events, level, style):
    if level <= 2:
        parts = [("What ", None), (field, "field"), (" appears in the date?", None)]
    elif style:
        parts = [
            ("Give the ", None),
            (field, "field"),
            (" of the entry in which ", None),
            (entities[entity], "entity"),
            (" ", None),
            (events[event], "event"),
            (".", None),
        ]
    else:
        parts = [
            ("What ", None),
            (field, "field"),
            (" was it when ", None),
            (entities[entity], "entity"),
            (" ", None),
            (events[event], "event"),
            ("?", None),
        ]
    question, spans = "", {}
    for value, role in parts:
        start = len(question)
        question += value
        if role:
            spans[f"query.{role}"] = (start, len(question))
    return question, spans


def _family(split, family_index):
    split_i = list(SPLITS).index(split)
    rng = Random(61036 + 1009 * split_i + family_index)
    entities = rng.sample(NAMES, 3)
    events = (*EVENT_STYLES[split_i][family_index % 2], "stamped the envelope")
    days = rng.sample(range(10, 29), 4)
    months = rng.sample(range(1, 13), 4)
    years = rng.sample(range(2011, 2040), 4)
    dates = list(zip(days, months, years, strict=True))
    order = list(product(range(2), repeat=2))
    rng.shuffle(order)
    # Build from separate draws for each family, then rotate two-/four-record source order.
    return rng, entities, events, dates, order


def generate(split, levels=LEVELS):
    for i in range(SPLITS[split]):
        rng, names, events, dates, full_order = _family(split, i)
        family = f"{split}-{i:02}"
        style = bool((i + list(SPLITS).index(split)) % 2)
        for level in levels:
            targets = (
                [(0, 0)]
                if level <= 2
                else ([(0, 0), (1, 0)] if level <= 4 else list(product(range(2), repeat=2)))
            )
            fields = ("month",) if level in (1, 3) else FIELDS
            order = [key for key in full_order if key in targets]
            date_of = dict(zip(list(product(range(2), repeat=2)), dates, strict=True))
            variants = [(fmt, "core") for fmt in FORMATS]
            if level >= 3:
                variants.extend(
                    [
                        ("day_first", "entity_swap"),
                        ("iso", "field_edit"),
                        ("month_first", "distractor"),
                    ]
                )
            if level >= 5:
                variants.extend([("mixed", "event_swap"), ("iso", "repeated_month")])
            for fmt, variant in variants:
                assigned = dict(date_of)
                if variant == "entity_swap":
                    assigned = {(e, v): date_of[1 - e, v] for e, v in date_of}
                if variant == "event_swap":
                    assigned = {(e, v): date_of[e, 1 - v] for e, v in date_of}
                if variant == "field_edit":
                    field_i = i % len(FIELDS)
                    replacement = next(
                        x
                        for x in (range(10, 29), range(1, 13), range(2011, 2040))[field_i]
                        if x not in {date[field_i] for date in dates}
                    )
                    original = list(assigned[0, 0])
                    original[field_i] = replacement
                    assigned[0, 0] = tuple(original)
                if variant == "repeated_month":
                    a, _, c = assigned[1, 1]
                    assigned[1, 1] = (a, assigned[0, 0][1], c)
                records = [(e, v, assigned[e, v]) for e, v in order]
                if variant == "distractor":
                    records.append((2, 2, assigned[1, 1]))
                context, source_spans = _source(
                    records,
                    names,
                    events,
                    fmt,
                    style,
                    longer=(i % 3 == 0 or variant == "distractor"),
                )
                for (entity, event), field in product(targets, fields):
                    question, query_spans = _query(
                        entity, event, field, names, events, level, style
                    )
                    answer = _value(assigned[entity, event], field)
                    # Single-source tasks need external foils. Multi-source tasks use all present field values.
                    choice_dates = [d for _, _, d in records] if level > 2 else dates
                    choices = sorted({_value(d, field) for d in choice_dates})
                    rng.shuffle(choices)
                    matches = [
                        j for j, (_, _, d) in enumerate(records) if _value(d, field) == answer
                    ]
                    start = len(context) + 1
                    span = {
                        **source_spans,
                        **{k: (a + start, b + start) for k, (a, b) in query_spans.items()},
                    }
                    id_ = f"{family}/L{level}/{fmt}/{variant}/{entity}{event}/{field}"
                    yield {
                        "id": id_,
                        "family": family,
                        "level": level,
                        "split": split,
                        "format": fmt,
                        "variant": variant,
                        "entity": entity,
                        "event": event,
                        "field": field,
                        "source_slot": order.index((entity, event)),
                        "matching_source_slots": matches,
                        "source_answers": [_value(d, field) for _, _, d in records],
                        "source_entities": [e for e, _, _ in records],
                        "source_events": [v for _, v, _ in records],
                        "context": context,
                        "question": question,
                        "spans": span,
                        "prompt": f"{context}\n{question}\nAnswer with only the requested value.\nAnswer:",
                        "prior": f"{'No entries are available.'}\n{question}\nAnswer with only the requested value.\nAnswer:",
                        "answer": answer,
                        "choices": choices,
                        "label_start_index": (i + entity + event) % len(choices),
                    }


def label_prompts(row):
    values = row["choices"]
    for order in range(len(values)):
        offset = (order + row["label_start_index"]) % len(values)
        rotated = values[offset:] + values[:offset]
        letters = LABELS[: len(rotated)]
        options = "\n".join(f"{a}. {v}" for a, v in zip(letters, rotated, strict=True))
        prompt = f"{row['context']}\n{row['question']}\n{options}\nAnswer with the option letter only.\nAnswer:"
        yield prompt, list(letters), letters[rotated.index(row["answer"])]


def normalize_generated(text, field):
    """Read the first answer line; report value-only compliance separately."""
    value = text.strip()
    if not value:
        return None, False
    first = value.splitlines()[0].strip()
    first = re.sub(r"^\s*(?:the (?:day|month|year) (?:is|was)|answer:)\s*", "", first, flags=re.I)
    first = first.strip(" `\"'*.")
    if field == "month":
        months = {m.casefold(): m for m in list(month_name)[1:]}
        abbr = {m[:3].casefold(): m for m in months.values()} | {"sept": "September"}
        result = (months | abbr).get(first.casefold())
    elif field == "day" and re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)?", first, re.I):
        day = int(re.match(r"\d+", first).group())
        result = str(day) if 1 <= day <= 31 else None
    elif field == "year" and re.fullmatch(r"\d{4}", first):
        result = first
    else:
        result = None
    return result, result is not None and value.casefold().rstrip(".") == first.casefold()


def summarize(rows):
    result = {}
    for level in LEVELS:
        subset = [r for r in rows if r["level"] == level]
        core = [r for r in subset if r["variant"] == "core"]
        if not core:
            continue
        modes = {}
        for mode in ("literal", "free", "label", "length_normalized", "format_compliance"):

            def score(row, m=mode):
                return row["scored"][m]

            marginal = paired_bootstrap((r["family"], score(r)) for r in core)
            by_family_context = defaultdict(list)
            for r in core:
                by_family_context[r["family"], r["format"]].append(r)
            complete = paired_bootstrap(
                (f, float(all(score(r) == 1 for r in block)))
                for (f, _), block in by_family_context.items()
            )
            cf = {}
            for variable in ("entity", "event", "field"):
                pairs = []
                keys = tuple(k for k in ("entity", "event", "field") if k != variable)
                for (f, _), block in by_family_context.items():
                    for j, a in enumerate(block):
                        for b in block[j + 1 :]:
                            if a["answer"] != b["answer"] and all(a[k] == b[k] for k in keys):
                                pairs.append((f, min(score(a), score(b))))
                if pairs:
                    cf[variable] = paired_bootstrap(pairs)
            comparators = sorted(core[0]["baselines"])
            advantages = {
                b: paired_bootstrap((r["family"], score(r) - r["baselines"][b]) for r in core)
                for b in comparators
            }
            strata = {
                k: paired_bootstrap(
                    (r["family"], score(r))
                    for r in core
                    if k in (r["field"], r["format"], f"slot_{r['source_slot']}")
                )
                for k in sorted(
                    {r["field"] for r in core}
                    | set(FORMATS)
                    | {f"slot_{r['source_slot']}" for r in core}
                )
            }
            variants = {
                v: paired_bootstrap((r["family"], score(r)) for r in subset if r["variant"] == v)
                for v in sorted({r["variant"] for r in subset} - {"core"})
            }
            assignment = {}
            for v in ("entity_swap", "event_swap", "field_edit"):
                matched = {
                    (r["family"], r["format"], r["entity"], r["event"], r["field"]): r for r in core
                }
                pairs = []
                for r in subset:
                    if r["variant"] != v:
                        continue
                    initial = matched[
                        (r["family"], r["format"], r["entity"], r["event"], r["field"])
                    ]
                    if r["answer"] != initial["answer"]:
                        pairs.append((r["family"], min(score(r), score(initial))))
                if pairs:
                    assignment[v] = paired_bootstrap(pairs)
            modes[mode] = {
                "accuracy": marginal,
                "complete_factorial": complete,
                "counterfactual": cf,
                "advantages": advantages,
                "strata": strata,
                "stress": variants,
                "natural_assignment_pairs": assignment,
            }
        result[str(level)] = {"core_rows": len(core), "rows": len(subset), "modes": modes}
    return result


def baseline_values(row, prior_lp):
    field_values = row["source_answers"]
    frequency = Counter(field_values)
    top = max(frequency.values())
    frequent = [v for v, n in frequency.items() if n == top]
    chance = 1 / len(row["choices"])
    # For a single source, reading its date is the task. Position heuristics are
    # uninformative comparators there and are tested only for compositional levels.
    base = {"uniform": chance, "prior": top_accuracy(prior_lp, row["choices"].index(row["answer"]))}
    if row["level"] >= 3:
        base.update(
            {
                "first": float(field_values[0] == row["answer"]),
                "last_nearest": float(field_values[-1] == row["answer"]),
                "most_frequent": (1 / len(frequent)) if row["answer"] in frequent else 0.0,
            }
        )
        if row["level"] >= 5:
            latest_entity = [
                v for i, v in enumerate(field_values) if row["source_entities"][i] == row["entity"]
            ]
            event_only = [
                v for i, v in enumerate(field_values) if row["source_events"][i] == row["event"]
            ]
            base["entity_only"] = float(latest_entity[-1] == row["answer"])
            base["event_only"] = float(event_only[-1] == row["answer"])
    return base


def top_accuracy(scores, correct):
    best = max(scores)
    return float(scores[correct] == best) / sum(v == best for v in scores)


def qualifies(cell, minimum_families):
    if not cell:
        return False
    for mode in CRITERIA["primary"]:
        m = cell["modes"][mode]
        if (
            m["accuracy"]["n"] < minimum_families
            or m["accuracy"]["mean"] < CRITERIA["min_accuracy"]
        ):
            return False
        if m["complete_factorial"]["mean"] < CRITERIA["min_complete_factorial"]:
            return False
        if any(s["mean"] < CRITERIA["min_core_stratum"] for s in m["strata"].values()):
            return False
        if any(s["ci95"][0] <= 0 for s in m["advantages"].values()):
            return False
        if any(
            s["mean"] < CRITERIA["min_counterfactual_pairs"] for s in m["counterfactual"].values()
        ):
            return False
        if any(
            s["mean"] < CRITERIA["min_matched_assignment"]
            for s in m["natural_assignment_pairs"].values()
        ):
            return False
    return True
