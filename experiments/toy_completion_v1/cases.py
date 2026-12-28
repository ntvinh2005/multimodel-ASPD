"""Reuse the archived arithmetic counterfactuals with explicit split separation."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import torch


def archived_triples(code_root: Path, data):
    """Extract only the existing pure generator, avoiding its script's CLI side effects."""
    source = code_root / "head_message.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "triples")
    namespace = {"torch": torch, "data": data}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["triples"]


def case_id(D, E):
    return hashlib.sha256(torch.cat([D, E]).to(torch.int64).numpy().tobytes()).hexdigest()


def excluded_input_ids(records):
    """Canonical identities from stored token arrays or matched-case records."""
    if isinstance(records, dict) and "input_ids" in records and "independent_input_rows" in records:
        tokens = torch.tensor(records["input_ids"], dtype=torch.long)
        return {case_id(row[:5].flip(0), row[6:11].flip(0)) for row in tokens}
    result = set()
    for row in records:
        result.update(i for triple in row["input_ids"] for i in triple)
    return result


def matched_cases(code_root, data, n, digit, chain_length, split, seed, *, excluded_ids=()):
    """Original changed-carry/same-carry triples, with ALL three inputs in one split.

    The original generator constrains only the recipient. Reject cross-split donors
    here so candidate discovery cannot expose a reserved confirmation input.
    """
    original = archived_triples(code_root, data)
    rng = torch.Generator().manual_seed(seed)
    excluded = set(excluded_ids)
    accepted, seen = [], set()
    while len(accepted) < n:
        D, ER, EC, ES, gR = original(max(n, 128), digit, chain_length, split, rng)
        keep = data.in_split(D, EC, split) & data.in_split(D, ES, split)
        for row in keep.nonzero().flatten().tolist():
            ids = [case_id(D[row], e[row]) for e in (ER, EC, ES)]
            if any(i in excluded or i in seen for i in ids):
                continue
            accepted.append((D[row], ER[row], EC[row], ES[row], gR[row], ids))
            seen.update(ids)
            if len(accepted) == n:
                break
    arrays = {key: torch.stack([row[i] for row in accepted])
              for i, key in enumerate(("D", "ER", "EC", "ES", "recipient_generates"))}
    arrays["input_ids"] = [row[5] for row in accepted]
    arrays["digit"] = digit
    arrays["chain_length"] = chain_length
    return arrays
