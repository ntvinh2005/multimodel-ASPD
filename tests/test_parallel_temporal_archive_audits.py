import numpy as np

from scripts.multimodel.audit_temporal_7417_overlap import A_COMPONENTS, B_COMPONENTS, audit
from scripts.multimodel.audit_temporal_natural_support import summarize


def test_two_edge_witness_requires_an_exact_shared_anchor():
    source = B_COMPONENTS[0]
    _, intermediate, target = A_COMPONENTS

    def record(anchor, parent, receiver):
        row = {"example": "same-example-label", "anchor": anchor, "target_component": receiver}
        edge = {"source": parent, "target": receiver, "E": -1.0, "w": 1.0, "rank": 1}
        return row, edge

    first = record("a", source, intermediate)
    disconnected = record("b", intermediate, target)
    connected = record("a", intermediate, target)
    results = audit([first, disconnected, connected])
    pair = next(r for r in results if r["source"] == source and r["target"] == target)
    assert pair["eligible_measured_targets"] == 2
    assert pair["via_one_count"] == 1
    assert pair["two_edge_witnesses"][0]["anchor"] == "a"


def test_document_marginal_baseline_preserves_document_frequency():
    document = np.array([0, 0, 1, 1, 1, 1])
    source = np.array([True, True, False, False, True, False])
    target = np.array([True, True, False, False, False, True])
    counts = summarize(source, target, document, ["a", "b"], np.array([2, 4]))
    assert counts["joint_firings"] == 2
    assert counts["pooled_marginal_expected_joint"] == 1.5
    assert counts["document_marginal_expected_joint"] == 2.25
    assert counts["joint_by_source_group"] == {"a": 2}
