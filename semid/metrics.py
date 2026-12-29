"""Per-user metrics, grouped by how popular the target item was in training."""
from collections import Counter

import numpy as np

GROUPS = ("all", "popular", "rare")


def popular_items(train_seqs, n_items):
    """Most-clicked items that together cover half of all training clicks."""
    counts = Counter(i for s in train_seqs for i in s)
    ordered = sorted(range(n_items), key=lambda i: (-counts[i], i))
    total, running, popular = sum(counts.values()), 0, set()
    for i in ordered:
        if running >= total / 2:
            break
        popular.add(i)
        running += counts[i]
    return popular, ordered


def hit_ndcg(ranked, targets, k):
    hit, ndcg = np.zeros(len(targets)), np.zeros(len(targets))
    for u, (top, t) in enumerate(zip(ranked, targets)):
        top = list(top[:k])
        if t in top:
            hit[u], ndcg[u] = 1.0, 1.0 / np.log2(top.index(t) + 2)
    return hit, ndcg


def summarise(ranked, targets, popular):
    is_pop = np.array([t in popular for t in targets])
    masks = {"all": np.ones(len(targets), bool), "popular": is_pop, "rare": ~is_pop}
    out = {g: {"users": int(m.sum())} for g, m in masks.items()}
    for k in (5, 10):
        hit, ndcg = hit_ndcg(ranked, targets, k)
        for g, m in masks.items():
            out[g][f"recall@{k}"] = float(hit[m].mean()) if m.any() else 0.0
            out[g][f"ndcg@{k}"] = float(ndcg[m].mean()) if m.any() else 0.0
    return out
