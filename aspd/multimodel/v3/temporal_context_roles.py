"""Matched role, wording and surface controls for Experiment A."""

from __future__ import annotations

from aspd.multimodel.v3.alignment import align_canonical_text
from aspd.multimodel.v3.induction import MODEL_ORDER, _alignment_payload

DATASET = "temporal-experiment-a-contextual-modulation-v1"
MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
NAMES = ("Morgan", "Jordan", "Taylor", "Avery", "Parker", "Bailey")

DAY_SETS = {"discovery": (1, 3, 5, 7, 9, 11, 13, 15), "heldout": (2, 4, 6, 8, 10, 12, 14, 16)}
ROLES = ("calendar", "warehouse", "document", "personal", "code")

# Cue-free phrasings characterize the role by use. Misleading arms put a
# stronger cue for the competing role in the same leading sentence.
PREFIXES = {
    "discovery": (
        (
            "The two fields tell us when the visitors should arrive.",
            "Use the two fields to locate the crate on a rack.",
            "The two fields identify a leaf in a published volume.",
            "The two fields identify an individual on the roster.",
            "Keep the two fields as arbitrary labels with no assigned use.",
        ),
        (
            "Read the pair as the scheduled day of the gathering.",
            "Read the pair as the rack and bin used to stow the parcel.",
            "Read the pair as the locator of a page filed with the minutes.",
            "Read the pair as a lookup key for one member in the register.",
            "Read the two fields as an arbitrary combination of symbols.",
        ),
    ),
    "heldout": (
        (
            "This record tells the crew when to meet at the station.",
            "This record tells the clerk where the spare parts were shelved.",
            "This record tells the archivist which page holds the original wording.",
            "This record specifies which attendee signed into the meeting.",
            "This record holds a pair of unrelated labels selected by a draw.",
        ),
        (
            "Interpret the fields as the day on which the classes resume.",
            "Interpret the fields as the address of the delivery in storage.",
            "Interpret the fields as the filing reference printed on the report.",
            "Interpret the fields as an enrollment reference for a single person.",
            "Interpret the fields as a pair of symbols without a referent.",
        ),
    ),
}
SHARED_CUES = {
    "discovery": "The earlier calendar and warehouse examples have been put aside.",
    "heldout": "The calendar and warehouse records discussed above do not apply to this item.",
}


def make_group(split, family, day, month, name):
    """Return matched same-surface rows and within-role structural controls."""
    group = f"{split}/context-{family:02d}"
    rows = []

    def row(role, wording, surface, prefix, fields):
        condition = f"{role}/{wording}/{surface}"
        prompt = f"{prefix} Recorded value: "
        lead = len(prompt)
        expression = " ".join(fields)
        boundaries = {"complete": lead + len(expression)}
        if len(fields) == 2:
            boundaries["first"] = lead + len(fields[0])
        month_position = next((i for i, item in enumerate(fields) if item == month), None)
        if month_position is not None:
            boundaries["month"] = lead + len(" ".join(fields[: month_position + 1]))
        rows.append(
            {
                "id": f"{group}/{condition}", "group": group, "split": split,
                "family": "role-and-surface", "condition": condition, "role": role,
                "wording": wording, "surface": surface, "expression": expression,
                "day": day, "month": month, "prompt": prompt + expression,
                "boundaries": boundaries,
            }
        )

    primary, alternate = PREFIXES[split]
    for idx, role in enumerate(ROLES):
        row(role, "plain", "day_month", primary[idx], (str(day), month))
        row(role, "paraphrase", "day_month", alternate[idx], (str(day), month))
        if role in ("calendar", "warehouse"):
            row(role, "cue_conflict", "day_month", SHARED_CUES[split] + " " + primary[idx], (str(day), month))
            row(role, "plain", "month_day", primary[idx], (month, str(day)))
            row(role, "plain", "month_only", primary[idx], (month,))
            row(role, "plain", "number_name", primary[idx], (str(day), name))
            row(role, "plain", "numeric_date", primary[idx], (f"{day:02d}/{MONTHS.index(month) + 1:02d}",))
            row(role, "plain", "changed_day", primary[idx], (str(day + 11), month))
    return rows


def candidate_groups(split):
    # Hold out exact day–month combinations and prose. Both splits contain
    # the same task categories; lexical identities may recur across splits.
    offset = 0 if split == "discovery" else 4
    for i, day in enumerate(DAY_SETS[split]):
        for swap in range(2):
            index = 2 * i + swap
            month = MONTHS[(i + 3 * swap + offset) % len(MONTHS)]
            name = NAMES[(i + 2 * swap + offset) % len(NAMES)]
            yield make_group(split, index, day, month, name)


def align_row(row, tokenizers):
    prompt = row["prompt"]
    aligned = align_canonical_text(
        prompt, document_id=row["id"], source_group=f"{DATASET}/{row['split']}",
        tokenizers=tokenizers, model_order=MODEL_ORDER, max_length=192,
    )
    alignment = _alignment_payload(aligned)
    by_boundary = {point["character_boundary"]: point for point in alignment["anchors"]}
    required = row["boundaries"]["complete"]
    if required not in by_boundary or any(d.truncated for d in aligned.tokenized.values()):
        raise ValueError(f"unaligned or truncated expression: {row['id']}")
    marked = {
        label: by_boundary.get(boundary) for label, boundary in row["boundaries"].items()
    }
    models = {
        key: {"input_ids": doc.input_ids, "attention_mask": doc.attention_mask}
        for key, doc in aligned.tokenized.items()
    }
    return {
        "example": {**row, "example_id": row["id"], "group_id": row["group"]},
        "alignment": alignment, "models": models, "marked": marked,
        "final_anchor_id": marked["complete"]["anchor_id"], "required_boundaries": [required],
    }


def validate_group(records):
    """Reject a matched group if its shared final token differs across primary role rows."""
    primary = [r for r in records if r["example"]["surface"] == "day_month"]
    for model in MODEL_ORDER:
        tokens = {
            r["models"][model]["input_ids"][r["marked"]["complete"]["positions"][model]["token_index"]]
            for r in primary
        }
        first = {r["marked"]["first"] is not None for r in primary}
        if len(tokens) != 1 or first != {True}:
            raise ValueError(f"{model} paired role surfaces do not align")
