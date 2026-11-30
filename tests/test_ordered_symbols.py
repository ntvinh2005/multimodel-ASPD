from collections import Counter

from aspd.multimodel.v3 import ordered_symbols as design


def endpoint(row, role):
    span = next(s for s in row["spans"] if s["role"] == role)
    return row["prompt"][span["start"] : span["stop"]]


def details(row):
    return row["metadata"]


def test_assigned_rank_sign_changes_without_changing_items_or_listed_order():
    for _, assigned, _ in design.examples(610364092):
        by_name = {r["condition"]: r for r in assigned}
        for left, right, name in design.CONTEXT_PAIRS:
            if name != "direction":
                continue
            lhs, rhs = by_name[left], by_name[right]
            assert details(lhs)["listed"] == details(rhs)["listed"]
            for role in ("first_endpoint", "second_endpoint"):
                assert endpoint(lhs, role) == endpoint(rhs, role)
            assert details(lhs)["rank_delta"] == -details(rhs)["rank_delta"]


def test_permutation_translation_and_magnitude_controls():
    for _, assigned, _ in design.examples(610364092):
        by_name = {r["condition"]: r for r in assigned}
        reference = details(by_name["a0-b0-forward"])
        for name in (
            "listed_order",
            "irrelevant_order",
            "paraphrase",
            "rank_translation",
            "connector",
        ):
            candidate = details(by_name[name])
            assert candidate["rank_delta"] == reference["rank_delta"]
            assert candidate["first"] == reference["first"]
            assert candidate["second"] == reference["second"]
        assert details(by_name["listed_order"])["listed"] == reference["listed"][::-1]
        assert details(by_name["irrelevant_order"])["irrelevant"] == reference["irrelevant"][::-1]
        assert details(by_name["listed_order"])["rank_map"] == reference["rank_map"]
        assert details(by_name["irrelevant_order"])["rank_map"] == reference["rank_map"]
        for entity, rank in reference["rank_map"].items():
            assert details(by_name["rank_translation"])["rank_map"][entity] == rank + 1
        closer = details(by_name["nearer"])["rank_delta"]
        assert closer * reference["rank_delta"] > 0
        assert abs(closer) == abs(reference["rank_delta"]) - 1


def test_no_behavior_answer_label_shortcut():
    counts = Counter()
    for _, assigned, _ in design.examples(610364092):
        for row in assigned[:8]:
            rank = details(row)["rank_delta"]
            labels = row["options"]
            assert int(labels[row["expected"]]) == rank
            assert -rank in map(int, labels.values())
            assert {abs(v) for v in map(int, labels.values())} == {
                abs(v) for v in map(int, labels.values()) if v > 0
            }
            counts[rank > 0, row["expected"]] += 1
    for label in ("A", "B", "C", "D"):
        assert abs(counts[True, label] - counts[False, label]) <= 2


def test_natural_ordinal_contrasts_and_explicit_unranked_controls():
    all_prompts = []
    for _, assigned, natural in design.examples(610364092):
        assert len(assigned) == 14
        assert len(natural) == 80
        all_prompts.extend(r["prompt"] for r in assigned + natural)
        by_domain = {(details(r)["domain"], details(r)["condition"]): details(r) for r in natural}
        for domain in design.ORDERED_DOMAINS:
            assert by_domain[domain, "forward"]["rank_delta"] == 2
            assert by_domain[domain, "reverse"]["rank_delta"] == -2
            assert by_domain[domain, "equal"]["rank_delta"] == 0
            assert by_domain[domain, "near"]["rank_delta"] == 1
            assert by_domain[domain, "same_distance"]["rank_delta"] == 2
        for domain in ("cities", "people", "colors"):
            assert by_domain[domain, "forward"]["rank_delta"] is None
    assert len(set(all_prompts)) == len(all_prompts)
