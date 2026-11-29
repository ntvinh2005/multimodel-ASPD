import numpy as np

from aspd.multimodel.cli.cluster_temporal_format import audit_clusters, distributions
from aspd.multimodel.cli.discover_temporal_format_components import localizations, profiles
from aspd.multimodel.cli.validate_temporal_format_edges import freeze_boundaries
from aspd.multimodel.v3.temporal_format import paired_ci


def test_prequery_localization_requires_both_directions_and_control_contrasts():
    plan = [{"model": "gemma", "field": "month", "layer": 9, "point": "suffix_completion"}]
    rows = [{"model": "gemma", "field": "month", "direction": direction, "arm": arm,
             "margin_gain": paired_ci([1.0]*20)}
            for direction in ("iso", "day_first")
            for arm in ("cross_format_different_date", "cross_minus_matched_norm", "cross_minus_cross_format_same_date")]
    accepted, rejected = localizations(plan, rows)
    assert accepted == plan and not rejected
    accepted, rejected = localizations(plan, rows[:-1])
    assert not accepted and rejected[0]["not_qualified"] == ["day_first/cross_minus_cross_format_same_date"]


def test_component_profiles_have_group_denominators_and_ot_deduplicates_groups():
    rows = [{"group": str(g), "field": "month", "point": "date_completion", "suffix": 0, "cell": cell}
            for g in range(20) for cell in "ABCD"]
    coeff = np.repeat(np.tile(np.array([1, 1, 3, 3.]), 20)[:, None], 2, axis=1)
    ids = ["gemma.L13.mlp_gate/147", "gemma.L13.mlp_down/149"]
    from aspd.multimodel.posthoc.ids import ComponentId

    samples = profiles(rows, coeff, list(map(ComponentId.from_key, ids)),
                       [{"model": "gemma", "field": "month", "layer": 13, "point": "date_completion"}], 200)
    assert samples[0]["semantic"] == {"n": 20, "mean": 2.0, "ci95": [2., 2.]}
    assert samples[0]["format"]["mean"] == 0
    dists = distributions([{"id": i, "write_norm": 1.} for i in ids], rows, coeff)
    ref = np.tile([1., 0.], (len(rows), 1))
    groups, mean = audit_clusters([{"id": "cluster", "members": ids}], dists, ref)
    assert groups[0]["heldoutDiameter"] == 0 and mean == 20
    first, n = dists[ids[0]]
    assert n == 20 and len({rows[i]["group"] for i in first.anchors}) == 8


def test_frozen_exact_boundaries_exclude_unisolated_edges_and_pick_matched_controls():
    u, v = "gemma.L13.mlp_gate/147", "gemma.L13.mlp_down/149"
    cu, cv = "gemma.L13.mlp_gate/247", "gemma.L13.mlp_down/249"
    next_v = "gemma.L14.mlp_down/149"
    edges = [{"model": "gemma", "field": "month", "point": "suffix_completion",
              "source": u, "target": t, "group": g, "format": fmt, "w": .2}
             for t in (v, next_v) for g in ("a", "b") for fmt in ("day_first", "iso")]
    fitted, unsupported = freeze_boundaries(edges, dict.fromkeys((u, v, cu, cv), {"beta": 1.}),
                                            dict.fromkeys((u, v, cu, cv), 1.), 3)
    assert fitted[0]["members"] == [v, u]
    assert fitted[0]["control"] == {v: cv, u: cu}
    assert unsupported[0]["target"] == next_v
