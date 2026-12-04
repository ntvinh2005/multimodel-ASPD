"""Prepare the natural-document canary or the sealed Phase 3A cohorts."""

import argparse
from pathlib import Path

from aspd.multimodel.cli.prepare_aspd_v3_negation import load_tokenizer_contract, read_contract
from aspd.multimodel.discovery.open_ended_data import collect
from aspd.multimodel.posthoc.v31_backend import load_frozen_config
from aspd.multimodel.v3.production_stream import load_pinned_pile_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--canary", action="store_true")
    parser.add_argument("--max-rows", type=int, default=3_000_000)
    args = parser.parse_args()
    _, reference = read_contract(args.config)
    _, tokenizers = load_tokenizer_contract(reference)
    training = load_frozen_config(reference["training_config"], reference["checkpoint"],
                                  skip_training_launch_evidence=True)
    dataset = load_pinned_pile_dataset(training.data.dataset_id, training.data.dataset_revision)
    collect(dataset, training, tokenizers, canary=args.canary, max_rows=args.max_rows, output=args.output)


if __name__ == "__main__":
    main()
