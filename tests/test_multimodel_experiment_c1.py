from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aspd.multimodel.v3.data import HashSplitPolicy
from aspd.multimodel.v3.experiment_c1 import (
    ARMS,
    CAPACITY,
    EXPOSURES,
    ORDER,
    POOLS,
    ArmStream,
    MatchedTrainingBridge,
    match_pool_digest,
    tokenizer_identities,
    validate_auxk_receipt,
)
from aspd.multimodel.v3.experiment_c_data import MixedAnchorStream, related_count
from aspd.multimodel.v3.model_owned import ModelOwnedMain2B
from aspd.multimodel.v3.production_stream import PileAlignedAnchorStream
from tests.test_multimodel_v3_2b import _tiny_registry, _TinyConfig
from tests.test_multimodel_v3_production import _StatefulRows


def test_tokenizer_fingerprint_uses_the_certified_truncation_state():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    def fresh_tokenizer():
        backend = Tokenizer(WordLevel({"[UNK]": 0, "ASPD": 1}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")

    fresh = {key: fresh_tokenizer() for key in ORDER}
    previously_used = {key: fresh_tokenizer() for key in ORDER}
    for tokenizer in previously_used.values():
        tokenizer("ASPD", truncation=True, max_length=16)
    spec = SimpleNamespace(
        base=SimpleNamespace(data={"sequence_length": 512}),
        layout_by_model={key: SimpleNamespace(tokenizer_revision="test") for key in ORDER},
    )
    assert tokenizer_identities(spec, fresh) == tokenizer_identities(spec, previously_used)
    fresh[ORDER[0]].add_tokens(["changed"])
    assert tokenizer_identities(spec, fresh) != tokenizer_identities(spec, previously_used)


class SpanTokenizer:
    is_fast = True

    def __init__(self, width):
        self.width = width

    def __call__(self, text, **kwargs):
        width = self.width
        offsets = [(i, min(i + width, len(text))) for i in range(0, len(text), width)]
        ids = [int.from_bytes(text[start:stop].encode(), "big") for start, stop in offsets]
        return {
            "input_ids": ids[: kwargs["max_length"]],
            "attention_mask": [1] * min(len(ids), kwargs["max_length"]),
            "offset_mapping": offsets[: kwargs["max_length"]],
        }

    def decode(self, tokens, **kwargs):
        return "".join(
            value.to_bytes((value.bit_length() + 7) // 8, "big").decode() for value in tokens
        )


def mixed(path: Path):
    path.mkdir()
    tokenizers = dict(
        zip(
            ORDER,
            (SpanTokenizer(1), SpanTokenizer(2), SpanTokenizer(1), SpanTokenizer(3)),
            strict=True,
        )
    )
    domains = [
        PileAlignedAnchorStream(
            dataset=_StatefulRows(
                [{"text": f"{domain}-{i:04}" + "abcdefghijkl" * 40} for i in range(100)]
            ),
            dataset_id=domain,
            dataset_revision="unit",
            tokenizers=tokenizers,
            tokenizer_revisions=dict.fromkeys(ORDER, "unit"),
            split_policy=HashSplitPolicy(1000, frozenset({0}), frozenset({1}), 0),
            dedup_path=path / f"{domain}.sqlite",
            model_order=ORDER,
            canonical_text_policy="exact_fast_tokenizer_offsets_and_exact_prefix_roundtrip_v2",
        )
        for domain in ("general", "related")
    ]
    return MixedAnchorStream(*domains, alignment_order=ORDER)


def test_four_tokenizers_first_then_project_both_arms_and_replay(tmp_path):
    source = mixed(tmp_path / "source")
    streams = []
    try:
        expected = [source.next_pool() for _ in range(3)]
        digests = [match_pool_digest(pool) for pool in expected]
        streams = [ArmStream(mixed(tmp_path / arm), order, digests) for arm, order in ARMS.items()]
        for index in range(3):
            for stream in streams:
                pool = stream.next_pool(pool_anchors=2048)
                assert pool.anchor_ids == expected[index].anchor_ids
                assert tuple(pool.models) == stream.order
                assert all(
                    tuple(row["raw_tokens"]) == stream.order for row in pool.source_observations
                )
                for key, native in pool.models.items():
                    assert native == expected[index].models[key]
                if index == 1:
                    saved = stream.state_dict()
                    assert saved["general"]["pending"] and saved["related"]["pending"]
                    next_pool = stream.next_pool(pool_anchors=2048)
                    stream.load_state_dict(saved)
                    assert next_pool.anchor_ids == expected[2].anchor_ids
        assert len({anchor for pool in expected for anchor in pool.anchor_ids}) == 3 * 2048
        assert expected[0].models["gemma"].anchor_token_indices[0] == 5
        assert expected[0].models["smol"].anchor_token_indices[0] == 2
        assert expected[0].models["milsub"].anchor_token_indices[0] == 1
    finally:
        for stream in streams:
            stream.close()
        source.close()


def test_reject_wrong_pool_digest(tmp_path):
    stream = ArmStream(mixed(tmp_path / "corpus"), ARMS["C1-A"], ["0" * 64])
    try:
        with pytest.raises(ValueError, match="differs from the common certificate"):
            stream.next_pool(pool_anchors=2048)
    finally:
        stream.close()


def test_matched_capacity_and_admission_boundaries():
    assert sum(related_count(i) for i in range(POOLS)) == CAPACITY["related"] == 1_000_243
    assert sum(CAPACITY.values()) == EXPOSURES == 10_002_432
    with pytest.raises(PermissionError, match="1,221 steps"):
        MatchedTrainingBridge(Path("/unused"), SimpleNamespace(mode="main"), "test")
    with pytest.raises(PermissionError, match="both decoder-shape"):
        validate_auxk_receipt({"git_sha": "test", "widths": {"2048": {}}}, "test")


def test_o_in_pre_is_explicit_and_leaves_historical_registry_unchanged():
    registry = _tiny_registry()
    original = next(iter(registry.values()))
    matched = replace(original, output_projection_pre=True)
    historical, new = (
        {target.logical_name: target for target in layout.targets()}
        for layout in (original, matched)
    )
    assert historical["o"].grounding_kind == "residual_mid"
    assert new["o"].grounding_kind == "residual_pre"
    assert historical["o"].physical_module_candidates == new["o"].physical_module_candidates
    assert all(new[key] == value for key, value in historical.items() if key != "o")


def test_shared_encoder_initialization_is_paired_despite_local_rng_and_width():
    config = _TinyConfig()
    registry = _tiny_registry()
    key = next(iter(registry))
    torch.manual_seed(123)
    first = ModelOwnedMain2B(config, registry, key, shared_seed=0)
    torch.manual_seed(456)
    changed = {**registry, key: replace(registry[key], hidden_size=registry[key].hidden_size + 4)}
    second = ModelOwnedMain2B(config, changed, key, shared_seed=0)
    for name, tensor in first.shared_encoders.state_dict().items():
        torch.testing.assert_close(
            tensor, second.shared_encoders.state_dict()[name], rtol=0, atol=0
        )
