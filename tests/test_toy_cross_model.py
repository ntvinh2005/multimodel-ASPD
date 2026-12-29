"""Cross-model role selection preserves physical coordinates."""

from experiments.toy_cross_model_v1.selection import distinct, transit_candidates


def test_dictionary_id_does_not_collapse_different_physical_operators():
    a = [1, "k_proj", 702, 9]
    b = [1, "v_proj", 702, 9]
    c = [0, "v_proj", 702, 9]
    assert distinct([a, b], [a, c]) == [a, b, c]


def test_split_candidate_keys_are_at_the_transit_and_layer_of_receiver():
    key = [1, "k_proj", 80, 9]
    earlier_key = [0, "k_proj", 80, 3]
    value = [1, "v_proj", 80, 9]
    path = {
        "receiver": [[1, "o_proj", 10, 12]],
        "positions": {
            "2": {
                "local": {"group": [key, earlier_key, value]},
                "candidates": [],
                "ranked_edges": [{"source": [1, "k_proj", 200, 12]}],
            }
        },
    }
    baseline, keys, propagation, generation = transit_candidates(path, 2)
    assert baseline == [key, earlier_key, value]
    assert keys == [key]
    assert propagation == [baseline, [key]]
    assert generation == [[value]]
