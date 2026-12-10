from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from aspd.multimodel.cli.experiment_c_source_representations import CONFIG_A, build_pool
from aspd.multimodel.cli.report_experiment_c_source_representations import (
    concentration,
    layer_targets,
)
from aspd.multimodel.cli.stage_c_representation_archive import PREFIXES, requested_files
from aspd.multimodel.v3.data import SourceDocument
from aspd.multimodel.v3.gate_collapse_recovery_config import load_gate_collapse_recovery_config
from aspd.multimodel.v3.source_representation import (
    aligned_cka,
    block_cka,
    centered,
    centered_gram,
    diversity,
    document_design,
    gram_cka,
    resample_gram,
    spectral_draws,
)


def test_known_spectrum_and_cross_document_cosine():
    x = torch.tensor([[2.0, 0], [-2, 0], [0, 1], [0, -1]])
    docs = torch.tensor([0, 0, 1, 1])
    row = diversity(x, docs)
    assert row["stable_rank"] == pytest.approx(1.25)
    assert row["top_variance"]["1"] == pytest.approx(0.8)
    assert row["cross_document_cosine"] == 0
    assert row["common_mean_energy"] == 0
    assert row["singular_values"] == pytest.approx([8**0.5, 2**0.5])
    assert diversity(layer_targets(x), docs)["effective_rank"] == pytest.approx(2)


def test_linear_cka_forms_and_within_matrix_agree():
    x = torch.randn(20, 4, generator=torch.Generator().manual_seed(1))
    y = torch.randn(20, 6, generator=torch.Generator().manual_seed(2))
    a, b = centered(x), centered(y)
    blocks = block_cka(a, b, 2, 3, a.T @ a, b.T @ b)
    assert blocks["concatenated"] == pytest.approx(float(aligned_cka(x, y)), rel=1e-6)
    assert blocks["layers"][0][1] == pytest.approx(float(aligned_cka(x[:, :2], y[:, 3:])), rel=1e-6)
    assert float(gram_cka(centered_gram(x), centered_gram(y))) == pytest.approx(
        float(aligned_cka(x, y)), rel=1e-6
    )
    assert float(aligned_cka(x, x * 4 + 3)) == pytest.approx(1)


def test_matched_document_bootstrap_and_null_keep_blocks():
    labels = [str(i // 3) for i in range(24)]
    pools = [i // 12 for i in range(24)]
    sampled, bootstrap, null = document_design(labels, pools, rows_per_document=2, draws=12)
    assert sampled.shape == (16,)
    for indices in null:
        for original, other in zip(
            sampled.reshape(-1, 2), sampled[indices].reshape(-1, 2), strict=True
        ):
            assert labels[original[0]] != labels[other[0]] == labels[other[1]]
            assert pools[original[0]] == pools[other[0]] == pools[other[1]]
            assert original[1] - original[0] == other[1] - other[0]
    x = torch.randn(16, 3, generator=torch.Generator().manual_seed(3))
    gram = centered_gram(x)
    assert torch.allclose(
        resample_gram(gram, bootstrap).mean(-1), torch.zeros(12, 16, dtype=torch.double)
    )
    observed = spectral_draws(gram, bootstrap[:1], 3)
    expected = diversity(x[bootstrap[0]], torch.arange(16))
    assert observed["effective_rank"][0] == pytest.approx(expected["effective_rank"], rel=1e-5)


@dataclass
class ToyTokenizer:
    is_fast = True

    def __call__(self, text, **kwargs):
        ids = [ord(char) for char in text]
        end = kwargs.get("max_length", len(text))
        return {
            "input_ids": ids[:end],
            "attention_mask": [1] * len(ids[:end]),
            "offset_mapping": [(i, i + 1) for i in range(len(ids[:end]))],
        }

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


def test_exact_pool_discards_end_of_document_and_never_reuses_it():
    tokenizers = {key: ToyTokenizer() for key in ("gemma", "smol", "reference", "milsub")}
    documents = iter(
        [
            SourceDocument("doc1", "data", "abcdef", "1"),
            SourceDocument("doc2", "data", "ghijkl", "2"),
        ]
    )
    used = set()
    a, rows, rejections = build_pool(documents, tokenizers, used, pool_size=4)
    b, _, _ = build_pool(documents, tokenizers, used, pool_size=4)
    assert set(a.document_ids).isdisjoint(b.document_ids)
    assert rows[-1]["native_token_positions"] == dict.fromkeys(tokenizers, 3)
    assert rejections["unused_pool_tail_anchors"] == 2


def test_concentration_keeps_selection_counts_and_entropy_distinct():
    full = concentration(torch.ones(8192))
    few = concentration(torch.tensor([9.0, 1.0] + [0.0] * 8190))
    assert full["effective_dictionary_size"] == pytest.approx(8192)
    assert few["selected_features"] == 2
    assert 1 < few["effective_dictionary_size"] < 2
    assert few["top1_share"] == 1


def test_checkpoint_archive_ignores_factor_and_optimizer_shards():
    @dataclass(frozen=True)
    class Key:
        fqn: str

    wanted = [prefix + "weight" for prefix in PREFIXES]
    all_keys = [*wanted, "model.matrix_bank.u", "optimizer.state.x"]
    metadata = SimpleNamespace(
        state_dict_metadata=dict.fromkeys(all_keys),
        storage_data={
            Key(name): SimpleNamespace(relative_path=f"{i}.distcp")
            for i, name in enumerate(all_keys)
        },
    )
    keys, files = requested_files(metadata)
    assert keys == sorted(wanted)
    assert files == [f"{i}.distcp" for i in range(4)]
    assert load_gate_collapse_recovery_config(CONFIG_A).objective.gate_logit_normalization == (
        "per_anchor_feature_zscore"
    )
