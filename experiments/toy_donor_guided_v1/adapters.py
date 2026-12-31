"""Linear donor targets, orthogonal output maps and live recipient gate reads."""
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from experiments.toy_transplant_v1.edit import Operator


def ridge(inputs, targets):
    x, y = inputs.double(), targets.double()
    gram = x.T @ x
    penalty = .001 * gram.diag().mean().clamp_min(1e-12)
    return torch.linalg.solve(gram + penalty * torch.eye(gram.shape[0], dtype=x.dtype), x.T @ y).T.float()


def procrustes(donor, recipient):
    d, r = donor.double(), recipient.double()
    dm, rm = d.mean(0), r.mean(0)
    u, _, vh = torch.linalg.svd((d-dm).T @ (r-rm), full_matrices=False)
    return (u @ vh).float(), dm.float(), rm.float()


def logistic(inputs, targets):
    x = inputs.double().numpy()
    y = targets.double().numpy()
    mean = x.mean(0)
    centered = x - mean
    scale = np.maximum(centered.std(0), 1e-6)
    z = np.column_stack((centered / scale, np.ones(len(x))))
    active = (y.min(0) != y.max(0))
    solution = np.zeros((z.shape[1], y.shape[1]))
    solution[-1, ~active] = 2*y[0, ~active] - 1

    if active.any():
        varying = y[:, active]

        def objective(theta):
            w = theta.reshape(z.shape[1], -1)
            score = z @ w
            residual = (expit(score) - varying) / len(z)
            value = (np.logaddexp(0., score) - varying*score).sum() / len(z)
            grad = z.T @ residual
            grad[:-1] += .01*w[:-1]
            return value + .005*(w[:-1]**2).sum(), grad.ravel()

        result = minimize(objective, solution[:, active].ravel(), jac=True,
                          method="L-BFGS-B", options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 400})
        if not result.success or not np.isfinite(result.x).all():
            raise ValueError(f"Gate optimization failed: {result.message}")
        solution[:, active] = result.x.reshape(z.shape[1], -1)
    slopes = solution[:-1] / scale[:, None]
    return torch.from_numpy(slopes.T.copy()).float(), torch.from_numpy(solution[-1] - mean @ slopes).float()


@dataclass(frozen=True)
class Gated:
    operator: Operator
    gate: torch.Tensor
    intercept: torch.Tensor

    @property
    def v(self):
        return self.operator.v

    @property
    def u(self):
        return self.operator.u

    def support(self, x):
        return (x.float() @ self.gate.T + self.intercept) >= 0.

    def write(self, x):
        x = x.float()
        return ((x @ self.v.T) * self.support(x)) @ self.u


def read_metrics(pred, truth):
    p, t = pred.double(), truth.double()
    rmse = float((p-t).square().mean().sqrt())
    pc, tc = p-p.mean(0), t-t.mean(0)
    denom = float(pc.norm() * tc.norm())
    variance = float(tc.square().mean())
    return {"n": t.numel(), "rmse": rmse, "fvu": rmse**2/variance if variance > 1e-16 else None,
            "correlation": float((pc*tc).sum())/denom if denom > 1e-12 else None}


def gate_metrics(pred, truth):
    p, t = pred.bool(), truth.bool()
    positive, called, true = int(t.sum()), int(p.sum()), int((p & t).sum())
    return {"n": t.numel(), "positive": positive, "predicted_positive": called,
            "precision": true/called if called else None, "recall": true/positive if positive else None,
            "agreement": float((p == t).double().mean()),
            "majority_agreement": max(positive, t.numel()-positive)/t.numel()}
