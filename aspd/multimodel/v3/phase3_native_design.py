"""Match numerically controlled native Phase III counterfactuals after behavior qualifies."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from aspd.multimodel.v3.induction import MODEL_ORDER


def qualified_level(decision):
    """Unavailable or discovery-only behavioral decisions do not admit causal discovery."""
    level = decision.get("level")
    if (
        decision.get("split") != "behavior_confirmation"
        or level not in (3, 4, 5)
        or set(decision.get("qualification", {}).get(str(level), {})) != set(MODEL_ORDER)
        or not all(decision["qualification"][str(level)].values())
    ):
        raise ValueError("native localization requires independent common behavioral qualification")
    return level


def native_pair_inventory(rows, model, level):
    """Inventory exact anchors and same-shape opportunities without joining distinct graphs."""
    if model not in MODEL_ORDER:
        raise ValueError("unregistered model")
    by_source = defaultdict(list)
    core = {}
    source_edits = []
    for row in rows:
        if row["level"] != level or row["split"] != "discovery":
            continue
        key = (row["family"], row["format"], row["entity"], row["event"], row["field"])
        if row["variant"] == "core":
            core[key] = row
            by_source[key[:2]].append(row)
        elif row["variant"] in ("entity_swap", "event_swap", "field_edit"):
            source_edits.append((key, row))

    def pair(a, b, variable):
        ar, br = a["models"][model], b["models"][model]
        ai, bi = ar["literal"]["ids"], br["literal"]["ids"]
        ap, bp = ar["positions"], br["positions"]
        a_end, b_end = ap["completed_source"] + 1, bp["completed_source"] + 1
        same_source = ai[:a_end] == bi[:b_end]
        if variable in ("entity", "event", "field") and not same_source:
            raise ValueError("query-only pair retokenizes the source")
        return {
            "family": a["family"],
            "format": a["format"],
            "model": model,
            "variable": variable,
            "recipient": a["id"],
            "donor": b["id"],
            "same_source": same_source,
            "same_sequence_shape": len(ai) == len(bi),
            "same_query_index": ap["answer_query"] == bp["answer_query"],
            "recipient_source": a["anchors"]["completed_source"],
            "donor_source": b["anchors"]["completed_source"],
            "recipient_query": a["anchors"]["answer_query"],
            "donor_query": b["anchors"]["answer_query"],
            "recipient_selected_slots": a["matching_source_slots"],
            "donor_selected_slots": b["matching_source_slots"],
            "recipient_value": a["answer"],
            "donor_value": b["answer"],
        }

    for group in by_source.values():
        for a, b in combinations(group, 2):
            diffs = tuple(var for var in ("entity", "event", "field") if a[var] != b[var])
            if len(diffs) == 1 and a["answer"] != b["answer"]:
                yield pair(a, b, diffs[0])
    for key, a in source_edits:
        control = core[key]
        if a["question"] != control["question"]:
            raise ValueError("source-only pair changed the query")
        if a["answer"] != control["answer"]:
            yield pair(control, a, a["variant"])
