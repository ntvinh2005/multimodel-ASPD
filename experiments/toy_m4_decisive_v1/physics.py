"""Physical K/V residual accounting for the original ASPD native-read edit."""

from __future__ import annotations

from copy import copy

import torch

MATRICES = ((1, "k_proj"), (1, "v_proj"))


class WriteTrace:
    """Read the actual projection input and writes before and after the intervention."""

    def __init__(self, tap, token):
        self.tap = tap
        self.token = token
        self.reads = {}

    def run(self, tokens, *, edit=None):
        def hook(matrix, x, y):
            edited = edit(matrix, x, y) if edit else None
            if matrix in MATRICES:
                j = self.token
                self.reads[matrix] = (
                    x[:, j].float(),
                    y[:, j].float(),
                    y[:, j].float() if edited is None else edited[:, j].float(),
                )
            return edited

        return self.tap.run(tokens, edit=hook)


def trace(arm, token):
    captured = WriteTrace(arm.tap, token)
    traced_arm = copy(arm)
    traced_arm.tap = captured
    return traced_arm, captured


def residual_parts(y_baseline, y_circuit, y_joint, read, independent, joint, g0, g1, u, bias):
    """Telescope the physical mismatch using fixed units and the original ASPD bias."""
    begin = (read * g0) @ u + bias
    separate = (independent * g0) @ u + bias
    paired = (joint * g0) @ u + bias
    native = (joint * g1) @ u + bias
    parts = {
        "unselected_independent": separate - begin - (y_circuit - y_baseline),
        "joint_donor_context": paired - separate,
        "donor_gate_support": native - paired,
        "differential_reconstruction": (y_joint - native) - (y_baseline - begin),
    }
    diagnostics = {
        "all_independent_frozen": y_baseline + separate - begin,
        "all_joint_frozen": y_baseline + paired - begin,
        "all_joint_donor_support": y_baseline + native - begin,
    }
    return parts, diagnostics


def fixed_support_span(gap, mask, unit_u):
    """Oracle fit over active write directions. The fitted coefficients are never executed."""
    sizes = []
    for residual, support in zip(gap, mask.bool(), strict=True):
        basis = unit_u[support].T
        if basis.shape[1]:
            residual = residual - basis @ (torch.linalg.pinv(basis, rtol=1e-5) @ residual)
        sizes.append(torch.linalg.vector_norm(residual))
    return torch.stack(sizes)


def select_rank_one(residual, delta, directions, excluded, budget):
    """One greedy fixed-coefficient fit in each physical matrix, with no learned scaling."""
    remaining = residual.clone().double()
    delta, directions = delta.double(), directions.double()
    gains = []
    skipped = set(excluded)
    scale = delta.square().sum(dim=0) * directions.square().sum(dim=1)
    for _ in range(budget):
        scores = 2 * ((remaining @ directions.T) * delta).sum(dim=0) - scale
        if skipped:
            scores[list(skipped)] = -torch.inf
        feature = int(scores.argmax())
        improvement = float(scores[feature])
        if improvement <= 1e-9:
            break
        skipped.add(feature)
        before = float(remaining.square().sum())
        remaining -= delta[:, feature, None] * directions[feature]
        gains.append(
            dict(
                id=feature,
                sse_gain=improvement,
                before=before,
                after=float(remaining.square().sum()),
            )
        )
    return gains


def summarize_gaps(rows, matrices=MATRICES):
    report = {}
    for matrix in matrices:
        records = [row[matrix] for row in rows]
        gap = torch.cat([row["gap"] for row in records])
        denominator = gap.square().sum().clamp_min(1e-12)
        entries = {}
        for name in records[0]["terms"]:
            part = torch.cat([row["terms"][name] for row in records])
            entries[name] = dict(
                rms=float(part.square().mean().sqrt()),
                signed_energy_share=float((part * gap).sum() / denominator),
            )
        report[matrix[1]] = dict(
            gap_rms=float(gap.square().mean().sqrt()),
            terms=entries,
            reconstructed_native_rms=float(
                torch.cat([row["native_error"] for row in records]).square().mean().sqrt()
            ),
            edited_input_reconstruction_rms=float(
                torch.cat([row["base_error"] for row in records]).square().mean().sqrt()
            ),
            frozen_span_residual_fraction=float(
                (
                    torch.cat([row["span_residual_norm"] for row in records]).square().sum()
                    / denominator
                ).sqrt()
            ),
            donor_on_recipient_off=float(
                torch.cat([row["donor_on_off"] for row in records]).sum()
                / torch.cat([row["donor_gate"] for row in records]).sum().clamp_min(1)
            ),
            max_telescope_error=float(max(row["closure"] for row in records)),
        )
    return report
