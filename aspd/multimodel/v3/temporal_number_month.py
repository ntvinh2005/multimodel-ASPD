"""Matched days, written months and source-token spans for A2."""

from __future__ import annotations

from random import Random

from aspd.multimodel.v3.induction import MODEL_ORDER
from aspd.multimodel.v3.temporal_context_roles import MONTHS, align_row

DATASET = "temporal-experiment-a2-number-month-v1"

TEMPLATES = {
    "discovery": (
        (
            "The appointment is scheduled for",
            "The delivery is planned for",
            "The inventory code reads",
        ),
        (
            "The session will take place on",
            "The team should gather on",
            "The label on the parcel reads",
        ),
        (
            "The interview takes place on",
            "The group is booked to meet on",
            "The warehouse code says",
        ),
    ),
    "heldout": (
        ("The repairs are booked for", "The work is due to start on", "The spare part bears code"),
        (
            "The concert is set for",
            "The musicians will perform on",
            "The ledger identifies it with",
        ),
        (
            "The crossing is arranged for",
            "The passengers are due to depart on",
            "The crate is marked",
        ),
        (
            "The examination begins on",
            "The candidates should report on",
            "The metal tag is stamped",
        ),
    ),
}


def families(split, seed):
    rng = Random(seed + int(split == "heldout"))
    schedule = list(range(12))
    rng.shuffle(schedule)
    for ix in range(100):
        base = (ix * 3 + int(split == "heldout")) % 10
        # Primary contrasts alternate the tens digit. A third value shares the first digit.
        d0, d1, d2 = 10 + base, 20 + (base + 3) % 10, 10 + (base + 4) % 10
        if ix % 2:
            d0, d1, d2 = 20 + base, 10 + (base + 3) % 10, 20 + (base + 4) % 10
        m0 = MONTHS[schedule[ix % 12]]
        m1 = MONTHS[schedule[(ix + 5) % 12]]
        template, wording, code = TEMPLATES[split][ix % len(TEMPLATES[split])]
        group = f"{split}/number-month-{ix:03}"
        rows = []

        def add(label, prefix, body, day, month, role="calendar", *, rows=rows, group=group):
            prompt = prefix + " " + body
            start = len(prefix) + 1
            bounds = {"complete": len(prompt)}
            span = None
            if day is not None:
                digit_start = prompt.index(str(day), start)
                span = [digit_start, digit_start + len(str(day))]
                bounds["number"] = span[1]
            if month and month in body:
                bounds["month"] = prompt.rindex(month) + len(month)
            rows.append(
                {
                    "id": f"{group}/{label}",
                    "group": group,
                    "split": split,
                    "family": "a2-number-month",
                    "condition": label,
                    "role": role,
                    "prompt": prompt,
                    "number_span": span,
                    "boundaries": bounds,
                    "day": day,
                    "month": month,
                }
            )

        for j, month in enumerate((m0, m1)):
            for i, day in enumerate((d0, d1, d2)):
                add(f"n{i}_m{j}", template, f"{day} {month}", day, month)
        for i, day in enumerate((d0, d1)):
            add(f"paraphrase{i}", wording, f"{day} {m0}", day, m0)
            add(f"code{i}", code, f"{day} {m0}", day, m0, "code")
            add(f"quantity{i}", "The ledger records", f"{day} items in {m0}", day, m0, "quantity")
        add("month_only", template, m0, None, m0)
        add("reversed", template, f"{m0} {d0}", d0, m0)
        add("ordinal_date", template, f"day {d0} of {m0}", d0, m0)
        add("numeric", template, f"{d0:02d}/{MONTHS.index(m0) + 1:02d}", d0, m0)
        add("nonmonth", code, f"{d0} Morgan", d0, "")
        yield rows


def native_number_span(prompt, offsets, bounds):
    if bounds is None:
        return []
    left, end = bounds
    positions = [i for i, (a, b) in enumerate(offsets) if a < end and b > left and a < b]
    if not positions:
        raise ValueError("number has no native token span")
    first, last = offsets[positions[0]][0], offsets[positions[-1]][1]
    if first > left or last < end or prompt[first:left].strip() or prompt[end:last].strip():
        raise ValueError("number tokens overlap another lexical field")
    return positions


def aligned_record(row, tokenizers):
    record = align_row(row, tokenizers)
    record["native_number"] = {}
    for model in MODEL_ORDER:
        raw = tokenizers[model](row["prompt"], return_offsets_mapping=True)
        if list(raw["input_ids"]) != list(record["models"][model]["input_ids"]):
            raise ValueError("offset tokenization differs from canonical alignment")
        try:
            span = native_number_span(row["prompt"], raw["offset_mapping"], row["number_span"])
        except ValueError:
            if row["condition"] != "numeric":
                raise
            # Numeric alternate-format rows may fuse delimiters with digits.
            span = []
        record["native_number"][model] = span
    return record


def validate_family(records):
    keyed = {r["example"]["condition"]: r for r in records}
    for model in MODEL_ORDER:
        for month in range(2):
            primary = [keyed[f"n{day}_m{month}"] for day in range(3)]
            positions = [r["native_number"][model] for r in primary]
            finals = [r["marked"]["complete"]["positions"][model]["token_index"] for r in primary]
            if not positions[0] or positions[1:] != positions[:1] * 2 or len(set(finals)) != 1:
                raise ValueError(f"{model} native span layout differs within number treatment")
            tokens = [r["models"][model]["input_ids"] for r in primary]
            masked = [
                tuple(x for i, x in enumerate(ids) if i not in positions[0]) for ids in tokens
            ]
            if len(set(masked)) != 1 or max(positions[0]) >= finals[0]:
                raise ValueError(f"{model} number treatment changes other native tokens")
            values = {tuple(ids[i] for i in positions[0]) for ids in tokens}
            if len(values) != 3:
                raise ValueError(f"{model} numerals do not tokenize distinctly")
        for role in ("paraphrase", "code", "quantity"):
            for index in (0, 1):
                row = keyed[f"{role}{index}"]
                rec = keyed[f"n{index}_m0"]
                donor_tokens = [
                    row["models"][model]["input_ids"][p] for p in row["native_number"][model]
                ]
                clean_tokens = [
                    rec["models"][model]["input_ids"][p] for p in rec["native_number"][model]
                ]
                if donor_tokens != clean_tokens:
                    raise ValueError(f"{model} donor does not preserve numeric token identity")
