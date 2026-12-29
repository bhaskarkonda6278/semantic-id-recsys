"""Semantic IDs: residual k-means, a balanced variant, a shuffle control,
and measures of code quality that need no recommender."""
from collections import Counter, defaultdict

import numpy as np
from sklearn.cluster import KMeans


def balanced_assign(x, centres):
    """Nearest centre that still has room. Items with most to lose choose first."""
    n, k = len(x), len(centres)
    cap = int(np.ceil(n / k))
    d = (x ** 2).sum(1)[:, None] - 2 * x @ centres.T + (centres ** 2).sum(1)[None]
    order = np.argsort(d, 1)
    two = np.take_along_axis(d, order[:, :2], 1)
    room = np.full(k, cap)
    labels = np.empty(n, dtype=int)
    for i in np.argsort(two[:, 0] - two[:, 1]):
        for c in order[i]:
            if room[c]:
                labels[i] = c
                room[c] -= 1
                break
    return labels


def cluster(x, k, balanced, seed, iters=10):
    km = KMeans(n_clusters=k, n_init=1, max_iter=50, random_state=seed).fit(x)
    centres, labels = km.cluster_centers_, km.labels_
    if balanced:
        for _ in range(iters):
            labels = balanced_assign(x, centres)
            centres = np.stack([x[labels == c].mean(0) if (labels == c).any() else centres[c]
                                for c in range(k)])
    return labels, centres


def resolve_by_index(columns):
    """TIGER's rule: items sharing all codes get an extra 0, 1, 2... code."""
    seen, extra = Counter(), []
    for row in zip(*columns):
        extra.append(seen[row])
        seen[row] += 1
    return np.column_stack(list(columns) + [np.array(extra)]).astype("int64")


def resolve_by_relocation(columns, residual, centres):
    """No extra code: a colliding item moves to the nearest free last-level code
    under the same prefix. `residual` is what the last level was asked to encode."""
    ids = np.column_stack(columns).astype("int64")
    groups = defaultdict(list)
    for i, row in enumerate(ids):
        groups[tuple(row[:-1])].append(i)
    d = (residual ** 2).sum(1)[:, None] - 2 * residual @ centres.T + (centres ** 2).sum(1)[None]
    for members in groups.values():
        assert len(members) <= len(centres), "a prefix holds more items than there are codes"
        # items closest to their own code keep it
        members = sorted(members, key=lambda i: d[i, ids[i, -1]])
        taken, waiting = set(), []
        for i in members:
            if ids[i, -1] in taken:
                waiting.append(i)
            else:
                taken.add(ids[i, -1])
        for i in waiting:
            code = next(c for c in np.argsort(d[i]) if c not in taken)
            ids[i, -1] = code
            taken.add(code)
    return ids


def build(emb, k=256, levels=3, balanced=False, seed=0, collision="index"):
    """Return the code array. `balanced` is one bool, or one bool per level."""
    if isinstance(balanced, bool):
        balanced = (balanced,) * levels
    residual, columns = emb.astype("float32").copy(), []
    for level in range(levels):
        labels, centres = cluster(residual, k, balanced[level], seed * 100 + level)
        if level == levels - 1:
            last_residual, last_centres = residual.copy(), centres
        residual -= centres[labels]
        columns.append(labels)
    if collision == "index":
        return resolve_by_index(columns)
    return resolve_by_relocation(columns, last_residual, last_centres)


def shuffle(ids, seed):
    """Keep every code group's size, but put random items in it."""
    return ids[np.random.default_rng(seed).permutation(len(ids))]


def shuffle_from(ids, level, seed):
    """Depth-controlled shuffle. Items sharing the first level-1 codes swap their
    remaining codes, so the code tree is unchanged but similarity is destroyed
    from `level` downwards. level=1 is the full shuffle."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, row in enumerate(ids):
        groups[tuple(row[:level - 1])].append(i)
    out = ids.copy()
    for members in groups.values():
        out[members] = ids[rng.permutation(members)]
    return out


def quality(ids, train_seqs, emb, k):
    """Measures that do not need a trained recommender."""
    level1 = ids[:, 0]
    counts = np.bincount(level1, minlength=k).astype(float)
    p = counts[counts > 0] / counts.sum()
    s = np.sort(counts)
    gini = float((2 * np.arange(1, k + 1) - k - 1) @ s / (k * s.sum()))
    a = np.array([x for seq in train_seqs for x in seq[:-1]], dtype=int)
    b = np.array([x for seq in train_seqs for x in seq[1:]], dtype=int)
    chance = float((p ** 2).sum())
    together = float((level1[a] == level1[b]).mean())
    unit = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-9)
    centre = np.stack([unit[level1 == c].mean(0) if counts[c] else unit[0] for c in range(k)])
    return {
        "usage_entropy": float(-(p * np.log(p)).sum() / np.log(k)),
        "usage_gini": gini,
        "items_sharing_3_codes": float(1 - len({tuple(r) for r in ids[:, :3]}) / len(ids)),
        "codes_used_per_level": [int(len(np.unique(ids[:, l]))) for l in range(3)],
        "co_bought_share_code": together,
        "co_bought_lift_over_chance": together / chance,
        "text_coherence": float((unit * centre[level1]).sum(1).mean()),
    }
