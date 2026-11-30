"""Registered natural continuation factorials and family-level admission."""

from __future__ import annotations

from calendar import month_name
from collections import defaultdict
from itertools import combinations, product
from random import Random

from aspd.multimodel.v3.deep_temporal import paired_bootstrap
from aspd.multimodel.v3.phase3_temporal import NAMES, top_accuracy

MONTHS = tuple(month_name)[1:]
DOMAINS = {
    "color": ("blue", "silver", "green", "red", "gold", "white", "black", "yellow"),
    "place": ("London", "Paris", "Rome", "Berlin", "Boston", "Miami", "Tokyo", "Madrid"),
}
CLASSES = ("n1", "n2_three", "n2_four", "n3", "n5_color", "n5_place")
PRIORITY = ("n3", "n2_four", "n2_three", "n1")
SPLITS = {
    "discovery": 12,
    "behavior_confirmation": 24,
    "circuit_confirmation": 24,
    "transfer": 24,
    "gg_discovery": 12,
    "gg_confirmation": 24,
    "gg_n2": 24,
    "gg_transfer": 24,
}
FORMATS = ("day_first", "month_first", "iso", "mixed")
PRIMARY_FORMATS = FORMATS[:2]
GG_MODELS = ("gemma", "granite")
RULE = {
    "accuracy": 0.85,
    "stratum": 0.70,
    "query_switch": 0.75,
    "assignment": 0.75,
    "reorder": 0.75,
    "complete_n3": 0.50,
    "minimum_rows_per_family_format": "one complete query factorial",
    "shortcut_ci_lower": "strictly positive paired family bootstrap, 95%",
    "order": list(PRIORITY),
    "primary_formats": list(PRIMARY_FORMATS),
    "primary_mode": "single native token in all three models with exact prefix",
    "tie_credit": "1/number tied",
    "cross_format": "separate descriptive analysis",
}
EVENTS = {
    "discovery": ("report", "ledger"),
    "behavior_confirmation": ("certificate", "invoice"),
    "circuit_confirmation": ("memo", "schedule"),
    "transfer": ("permit", "manifest"),
    "gg_discovery": ("report", "ledger"),
    "gg_confirmation": ("certificate", "invoice"),
    "gg_n2": ("register", "memo"),
    "gg_transfer": ("notice", "record"),
}


def _render(value, day, year, fmt):
    number = MONTHS.index(value) + 1
    if fmt == "iso":
        text = f"{year}-{number:02}-{day:02}"
        return text, (5, 7)
    if fmt == "month_first":
        return f"{value} {day}, {year}", (0, len(value))
    return f"{day} {value} {year}", (len(str(day)) + 1, len(str(day)) + 1 + len(value))


def _mark(spans, label, start, text):
    spans[label] = (start, start + len(text))


def generate(split, tasks=CLASSES):
    si = list(SPLITS).index(split)
    for i in range(SPLITS[split]):
        rng = Random(21061036 + si * 1777 + i)
        names = rng.sample(NAMES, 4)
        dates = list(
            zip(
                rng.sample(MONTHS, 5),
                rng.sample(range(10, 29), 5),
                rng.sample(range(1986, 2041), 5),
                strict=True,
            )
        )
        events = EVENTS[split]
        for task in tasks:
            domain = task.removeprefix("n5_") if task.startswith("n5_") else None
            n = {"n1": 2, "n2_three": 3, "n2_four": 4, "n3": 4}.get(task, 3)
            roles = (
                list(product(range(2), repeat=2)) if task == "n3" else [(e, 0) for e in range(n)]
            )
            order = roles.copy()
            Random(4173 + si * 77 + i).shuffle(order)
            if domain:
                values = rng.sample(DOMAINS[domain], n + 1)
                specs = [(values[k], 0, 0) for k in range(n + 1)]
            else:
                specs = dates
            original = dict(zip(roles, specs[:n], strict=True))
            formats = ("categorical",) if domain else FORMATS
            variants = [(fmt, "core") for fmt in formats]
            variants += [
                (fmt, arm)
                for fmt in formats[:2]
                for arm in ("entity_swap", "reorder", "irrelevant")
            ]
            if task == "n3":
                variants += [(fmt, "event_swap") for fmt in PRIMARY_FORMATS]
            if task == "n1" and split.startswith("gg_"):
                variants += [
                    (fmt, arm)
                    for fmt in PRIMARY_FORMATS
                    for arm in ("selected", "paraphrase", "prefix")
                ]
            for fmt, variant in variants:
                positions = order[::-1] if variant == "reorder" else order
                mapping = dict(original)
                if variant == "entity_swap":
                    group = list(range(2 if task == "n3" else n))
                    mapping = {(e, v): original[(group[(e + 1) % len(group)], v)] for e, v in roles}
                elif variant == "event_swap":
                    mapping = {(e, v): original[e, 1 - v] for e, v in roles}
                for e, v in roles:
                    visible = dict(mapping)
                    if variant == "irrelevant":
                        other = next(role for role in positions[::-1] if role != (e, v))
                        visible[other] = (
                            (specs[n][0], *visible[other][1:])
                            if split.startswith("gg_") and not domain
                            else specs[n]
                        )
                    if variant == "selected":
                        visible[e, v] = (specs[n][0], *visible[e, v][1:])
                    spans = {}
                    parts = ["The records remained in the folder."] if variant == "prefix" else []
                    cursor = sum(len(line) + 1 for line in parts)
                    for slot, (se, sv) in enumerate(positions):
                        name, event = names[se], events[sv]
                        value, day, year = visible[se, sv]
                        if domain:
                            desc = "assigned color" if domain == "color" else "departure city"
                            prefix = f"{name}'s {desc} was "
                            stamp, month_span = value, (0, len(value))
                            _mark(spans, f"source.{slot}.entity", cursor, name)
                        else:
                            local = (
                                ("day_first", "iso", "month_first")[roles.index((se, sv)) % 3]
                                if fmt == "mixed"
                                else fmt
                            )
                            stamp, month_span = _render(value, day, year, local)
                            if i % 2:
                                prefix = f"{name} dated the {event} "
                                p_name, p_event = 0, len(name) + len(" dated the ")
                            else:
                                prefix = f"The {event} for {name} was dated "
                                p_name, p_event = (
                                    len("The ") + len(event) + len(" for "),
                                    len("The "),
                                )
                            _mark(spans, f"source.{slot}.entity", cursor + p_name, name)
                            _mark(spans, f"source.{slot}.event", cursor + p_event, event)
                        start = cursor + len(prefix)
                        _mark(spans, f"source.{slot}.date", start, stamp)
                        spans[f"source.{slot}.value"] = (
                            start + month_span[0],
                            start + month_span[1],
                        )
                        part = prefix + stamp + "."
                        parts.append(part)
                        cursor += len(part) + 1
                    context = "\n".join(parts)
                    name, event = names[e], events[v]
                    if domain:
                        desc = "assigned color" if domain == "color" else "departure city"
                        query = f"{name}'s {desc} was"
                        q_name = 0
                        q_event = None
                    elif i % 2:
                        query = f"{name}'s {event} was dated in the month of"
                        q_name, q_event = 0, len(name) + len("'s ")
                    else:
                        query = f"The month on {name}'s {event} was"
                        q_name, q_event = (
                            len("The month on "),
                            len("The month on ") + len(name) + len("'s "),
                        )
                    if variant == "paraphrase":
                        query = query.replace("month on ", "month for ").replace(
                            "dated in ", "dated during "
                        )
                        q_name = query.index(name)
                        q_event = query.index(event)
                    offset = len(context) + 2
                    _mark(spans, "query.entity", offset + q_name, name)
                    if q_event is not None:
                        _mark(spans, "query.event", offset + q_event, event)
                    spans["completed_source"] = (len(context) - 1, len(context))
                    prompt = context + "\n\n" + query
                    spans["receiver"] = (len(prompt) - 1, len(prompt))
                    options = sorted(x[0] for x in visible.values())
                    answer = visible[e, v][0]
                    records = [
                        {"entity": se, "event": sv, "value": visible[se, sv][0]}
                        for se, sv in positions
                    ]
                    yield {
                        "id": f"iiin-{split}-{i:02}/{task}/{fmt}/{variant}/{e}{v}",
                        "family": f"iiin-{split}-{i:02}",
                        "split": split,
                        "task": task,
                        "format": fmt,
                        "variant": variant,
                        "entity": e,
                        "event": v,
                        "style": i % 2,
                        "context": context,
                        "prompt": prompt,
                        "prior": query,
                        "source_slot": positions.index((e, v)),
                        "records": records,
                        "spans": spans,
                        "answer": answer,
                        "options": options,
                    }


def shortcuts(row, prior, counts):
    options, answer = row["options"], row["answer"]
    records = row["records"]
    out = {
        "uniform": 1 / len(options),
        "source_free_prior": top_accuracy(prior, options.index(answer)),
        "first": float(records[0]["value"] == answer),
        "last_nearest": float(records[-1]["value"] == answer),
        "fixed_entity": float(
            next(rec["value"] for rec in records if rec["entity"] == 0) == answer
        ),
        "fixed_value": float(options[0] == answer),
        "repeated_token_copy": top_accuracy(counts, options.index(answer)),
    }
    if row["task"] == "n3":
        for key in ("entity", "event"):
            out[f"{key}_only"] = float(
                next(rec["value"] for rec in records[::-1] if rec[key] == row[key]) == answer
            )
    return out


def tables(rows):
    output = {}
    for task in sorted({r["task"] for r in rows}):
        group = [r for r in rows if r["task"] == task]
        slices = {}
        for panel, formats in (
            ("primary", PRIMARY_FORMATS),
            ("iso", ("iso",)),
            ("mixed", ("mixed",)),
            ("categorical", ("categorical",)),
        ):
            candidates = [r for r in group if r["format"] in formats and r["common_single"]]
            primary = [r for r in candidates if r["variant"] == "core"]
            if not primary:
                continue
            indexed = {r["id"]: r for r in primary}
            grouped = defaultdict(list)
            for row in primary:
                grouped[row["family"], row["format"]].append(row)
            pair = defaultdict(list)
            edits = defaultdict(list)
            for key, block in grouped.items():
                for a, b in combinations(block, 2):
                    changed = tuple(v for v in ("entity", "event") if a[v] != b[v])
                    if changed:
                        pair["_".join(changed)].append((key[0], min(a["correct"], b["correct"])))
            for r in candidates:
                kind = r["variant"]
                if kind != "core":
                    other = indexed.get(r["id"].replace("/" + kind + "/", "/core/"))
                    if other is not None:
                        edits[kind].append((r["family"], min(other["correct"], r["correct"])))
            vals = {str(s) for s in {r["source_slot"] for r in primary}}
            slices[panel] = {
                "core_rows": len(primary),
                "complete_contexts": len(grouped),
                "coverage_complete": all(len(v) == len(v[0]["options"]) for v in grouped.values()),
                "accuracy": paired_bootstrap((r["family"], r["correct"]) for r in primary),
                "argmax": paired_bootstrap((r["family"], float(r["rank"] == 1)) for r in primary),
                "margin": paired_bootstrap((r["family"], r["margin"]) for r in primary),
                "complete": paired_bootstrap(
                    (f, float(all(r["correct"] == 1 for r in block)))
                    for (f, _), block in grouped.items()
                ),
                "position": {
                    s: paired_bootstrap(
                        (r["family"], r["correct"]) for r in primary if str(r["source_slot"]) == s
                    )
                    for s in sorted(vals)
                },
                "format": {
                    k: paired_bootstrap(
                        (r["family"], r["correct"]) for r in primary if r["format"] == k
                    )
                    for k in formats
                },
                "switch": {k: paired_bootstrap(x) for k, x in pair.items()},
                "edits": {k: paired_bootstrap(x) for k, x in edits.items()},
                "baseline": {
                    k: paired_bootstrap((r["family"], r["baselines"][k]) for r in primary)
                    for k in primary[0]["baselines"]
                },
                "advantages": {
                    k: paired_bootstrap(
                        (r["family"], r["correct"] - r["baselines"][k]) for r in primary
                    )
                    for k in primary[0]["baselines"]
                },
            }
        seq = [r for r in group if r["variant"] == "core" and not r["common_single"]]
        output[task] = {
            **slices,
            "sequence": {
                "rows": len(seq),
                "accuracy": paired_bootstrap((r["family"], r["correct"]) for r in seq),
                "margin": paired_bootstrap((r["family"], r["margin"]) for r in seq),
            },
        }
    return output


def failures(task, tab, n):
    if tab is None:
        return ["missing single-token written results"]
    expected = 2 * n
    if tab["complete_contexts"] != expected or not tab["coverage_complete"]:
        return ["incomplete common-token query factorial"]
    problems = []
    if tab["accuracy"]["n"] != n or tab["accuracy"]["mean"] < RULE["accuracy"]:
        problems.append("accuracy")
    if any(
        v["mean"] is None or v["mean"] < RULE["stratum"]
        for v in (*tab["position"].values(), *tab["format"].values())
    ):
        problems.append("position_or_format")
    if any(
        tab["switch"].get(k, {}).get("mean", 0) < RULE["query_switch"]
        for k in (("entity", "event") if task == "n3" else ("entity",))
    ):
        problems.append("query_switch")
    if any(
        tab["edits"].get(k, {}).get("mean", 0) < RULE["assignment"]
        for k in (("entity_swap", "event_swap") if task == "n3" else ("entity_swap",))
    ):
        problems.append("assignment")
    if tab["edits"].get("reorder", {}).get("mean", 0) < RULE["reorder"]:
        problems.append("reorder")
    if task == "n3" and tab["complete"]["mean"] < RULE["complete_n3"]:
        problems.append("factorial")
    if any(v["ci95"][0] <= 0 for v in tab["advantages"].values()):
        problems.append("shortcut")
    return problems
