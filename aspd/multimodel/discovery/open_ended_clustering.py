"""Unsupervised baselines and overlapping, shared-private pattern discovery."""

from __future__ import annotations

import itertools
import re
from collections import Counter

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import svds

MODELS = ("gemma", "smol", "granite")
WORD = re.compile(r"\w+")
EPS = 1e-8


def unit(x):
    if sparse.issparse(x):
        lengths = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
        return x.multiply((1.0 / np.maximum(lengths, EPS))[:, None]).tocsr()
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), EPS)


def present(x):
    return np.diff(x.indptr) > 0 if sparse.issparse(x) else np.any(x != 0, axis=1)


def split_sign(x):
    """Expose signed channels to nonnegative factorization without rectifying negatives away."""
    return sparse.hstack([x.maximum(0), (-x).maximum(0)], format="csr")


def sparse_text(texts, fit, columns):
    tokens = [Counter(WORD.findall(row.casefold())) for row in texts]
    df = Counter(term for i in fit for term in tokens[i])
    names = sorted((term for term, n in df.items() if n >= 2), key=lambda term: (-df[term], term))[:columns]
    if len(names) < 2:
        raise ValueError("insufficient repeated discovery text vocabulary for E0")
    vocab = {term: i for i, term in enumerate(names)}
    ij, data = [[], []], []
    for i, row in enumerate(tokens):
        for term, count in row.items():
            if term in vocab:
                ij[0].append(i)
                ij[1].append(vocab[term])
                data.append((1 + np.log(count)) * (1 + np.log((1 + len(fit)) / (1 + df[term]))))
    return unit(sparse.csr_matrix((np.array(data, np.float32), ij), shape=(len(texts), len(names)))), names


def embedding(x, fit, dimensions, seed):
    n = min(dimensions, len(fit) - 1, x.shape[1] - 1)
    if n < 1:
        raise ValueError("representation has no projected dimensions")
    training = x[fit]
    if sparse.issparse(training):
        _, _, vectors = svds(training, k=n, random_state=seed)
        vectors = vectors[::-1]
    else:
        _, _, vectors = np.linalg.svd(training, full_matrices=False)
        vectors = vectors[:n]
    # Resolve arbitrary SVD sign for replay and repeated runs.
    for row in vectors:
        row *= np.sign(row[np.argmax(np.abs(row))])
    return (x @ vectors.T).astype(np.float32), vectors


def physical_columns(x, fit, count):
    energy = np.asarray(x[fit].multiply(x[fit]).sum(axis=0)).ravel()
    keep = np.flatnonzero(energy > 0)
    keep = keep[np.argsort(-energy[keep], kind="stable")[:count]]
    return x[:, keep].tocsr(), keep, float(energy[keep].sum() / max(energy.sum(), EPS))


def spherical(x, fit, rank, iterations, seed):
    ready = fit[present(x[fit])]
    if len(ready) < rank:
        raise ValueError("insufficient measured discovery rows for spherical k-means")
    rng = np.random.default_rng(seed)
    centers = x[rng.choice(ready, rank, replace=False)]
    centers = centers.toarray() if sparse.issparse(centers) else centers.copy()
    xfit = x[ready]
    labels = np.full(len(ready), -1)
    for _ in range(iterations):
        assigned = np.asarray(xfit @ centers.T).argmax(axis=1)
        if np.array_equal(assigned, labels):
            break
        labels = assigned
        onehot = sparse.csr_matrix((np.ones(len(ready), np.float32), (np.arange(len(ready)), labels)),
                                   shape=(len(ready), rank))
        centers = (onehot.T @ xfit)
        if sparse.issparse(centers):
            centers = centers.toarray()
        empty = ~np.any(centers, axis=1)
        if empty.any():
            replaced = x[rng.choice(ready, empty.sum(), replace=False)]
            centers[empty] = replaced.toarray() if sparse.issparse(replaced) else replaced
        centers = unit(centers)
    scores = np.asarray(x @ centers.T)
    return scores, centers


def groups_for_rank(rank, keys):
    masks = [combo for size in range(len(keys), 0, -1) for combo in itertools.combinations(keys, size)]
    return [masks[i % len(masks)] for i in range(rank)]


def nmf(views, fit, rank, iterations, seed, l1, *, shared_private=False, private_weight=1.):
    """Sparse Euclidean NMF with nonnegative context weights and view-masked factors.

    A factor can be available to every view, a pair of views, or one private view.
    A shared factor has a common context loading and separate physical bases.
    """
    rng = np.random.default_rng(seed)
    groups = groups_for_rank(rank, list(views)) if shared_private else [tuple(views)] * rank
    allow = {m: np.array([m in pair for pair in groups])[:, None] for m in views}
    weight = {m: np.array([private_weight if len(g) == 1 and shared_private else 1 for g in groups],
                          np.float32)[:, None] for m in views}
    bases = {m: (rng.random((rank, x.shape[1]), dtype=np.float32) + EPS) * allow[m] for m, x in views.items()}
    train = {m: x[fit] for m, x in views.items()}
    h = rng.random((len(fit), rank), dtype=np.float32) + EPS
    def renorm(loadings):
        norm = np.sqrt(sum(np.square(b).sum(axis=1) for b in bases.values()))
        norm = np.maximum(norm, EPS)
        for b in bases.values():
            b /= norm[:, None]
        loadings *= norm
    def update_h(loadings, inputs):
        numer = sum(x @ b.T for x, b in zip(inputs.values(), bases.values(), strict=True))
        gram = sum(b @ b.T for b in bases.values())
        penalty = np.where([len(g) == 1 and shared_private for g in groups], l1 * private_weight, l1)
        loadings *= numer / np.maximum(loadings @ gram + penalty, EPS)
    renorm(h)
    for _ in range(iterations):
        update_h(h, train)
        for m, x in train.items():
            b = bases[m]
            b *= np.asarray(x.T @ h).T / np.maximum((h.T @ h) @ b + EPS * weight[m], EPS)
        renorm(h)
    # Frozen-basis, independent inference for development rows and view recovery.
    scores = infer_nmf(views, bases, iterations, l1, groups, private_weight if shared_private else 1.)
    scores[fit] = h
    return scores, bases, groups


def infer_nmf(views, bases, iterations, l1, groups, private_weight=1.):
    h = np.full((next(iter(views.values())).shape[0], len(groups)), 1.0 / len(groups), np.float32)
    numer = sum(x @ bases[m].T for m, x in views.items())
    gram = sum(bases[m] @ bases[m].T for m in views)
    penalty = np.where([len(g) == 1 for g in groups], l1 * private_weight, l1)
    for _ in range(iterations):
        h *= numer / np.maximum(h @ gram + penalty, EPS)
    return h


def membership(scores, fit, valid, *, overlapping, quantile):
    supports = np.zeros_like(scores, dtype=bool)
    if overlapping:
        positive = scores[fit] > EPS
        thresholds = np.array([
            np.quantile(scores[fit, j][positive[:, j]], quantile) if positive[:, j].any() else np.inf
            for j in range(scores.shape[1])
        ])
        supports = (scores >= thresholds) & (scores > EPS)
    else:
        thresholds = None
        supports[np.arange(len(scores)), scores.argmax(axis=1)] = True
    return supports & valid[:, None], thresholds


def jaccard(a, b):
    af, bf = a.astype(np.float64), b.astype(np.float64)
    inter = af.T @ bf
    union = af.sum(axis=0)[:, None] + bf.sum(axis=0)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def heldout_matching(main, other, fit, evaluation):
    similarity = jaccard(main[fit], other[fit])
    a, b = linear_sum_assignment(-similarity)
    tested = jaccard(main[evaluation], other[evaluation])
    return np.array([tested[j, b[np.where(a == j)[0][0]]] for j in range(main.shape[1])])


def pattern_metrics(membership_rows, scores, evaluation, text, confidence, component_share, sources):
    result = []
    lexical_rows = present(text)
    for j in range(membership_rows.shape[1]):
        current = evaluation[membership_rows[evaluation, j]]
        outside = evaluation[~membership_rows[evaluation, j]]
        source_counts = Counter(sources[i] for i in current)
        lexical = current[lexical_rows[current]]
        centroid = np.asarray(text[lexical].sum(axis=0)).ravel()
        cosine = centroid @ centroid if len(lexical) else 0.
        lexical_cohesion = ((cosine-len(lexical))/(len(lexical)*(len(lexical)-1))) if len(lexical) >= 2 else None
        hist = np.array(list(source_counts.values()), np.float64) / max(1, len(current))
        result.append({
            "developmentDocuments": len(current),
            "developmentCoverage": float(len(current) / max(1, len(evaluation))),
            "sourceCounts": dict(source_counts),
            "effectiveSourceCount": float(np.exp(-sum(hist * np.log(hist)))) if len(hist) else None,
            "lexicalCohesion": float(lexical_cohesion) if lexical_cohesion is not None else None,
            "meanMemberConfidence": float(confidence[current].mean()) if len(current) else None,
            "meanOtherConfidence": float(confidence[outside].mean()) if len(outside) else None,
            "componentShare": component_share[j],
        })
    return result
