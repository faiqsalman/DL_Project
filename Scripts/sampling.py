"""Training-distribution construction (the experimental intervention).

Every mode returns a list of image names with the SAME number of entries
(`n_total`, default = size of the natural train split), so all runs make the same
number of optimizer updates per epoch.  Ultralytics reads the list as a .txt of
image paths; an image that appears k times is simply seen k times per epoch.

  natural : every training image once               (ordinary distribution)
  over    : groups drawn to equal quotas; groups with too few images are repeated
            (each image k or k+1 times, capped by `max_repeat`)
  under   : every group cut down to at most `under_ref` images, then the small
            pool is cycled to fill n_total entries
"""
from __future__ import annotations

import math

import numpy as np

from .config import GROUPS


def group_quotas(counts, n_total, weights=None, max_repeat=10.0):
    """Split n_total entries across groups.

    Default weights are equal for every non-empty group.  A group can never get more
    than max_repeat * (its number of unique images); the surplus is redistributed
    over the other groups (water-filling).
    """
    groups = [g for g in GROUPS if counts.get(g, 0) > 0]
    w = {g: float((weights or {}).get(g, 1.0)) for g in groups}
    quotas, active, remaining = {}, list(groups), float(n_total)
    while active:
        wsum = sum(w[g] for g in active)
        over = [g for g in active if max_repeat is not None and remaining * w[g] / wsum > max_repeat * counts[g]]
        if not over:
            break
        for g in over:
            quotas[g] = max_repeat * counts[g]
            remaining -= quotas[g]
            active.remove(g)
    if not active and remaining > 1:  # caps too tight to fill n_total: relax them
        return group_quotas(counts, n_total, weights, None)
    wsum = sum(w[g] for g in active)
    for g in active:
        quotas[g] = remaining * w[g] / wsum
    # largest-remainder rounding so the quotas sum exactly to n_total
    floors = {g: int(math.floor(q)) for g, q in quotas.items()}
    short = int(n_total - sum(floors.values()))
    for g in sorted(quotas, key=lambda g: quotas[g] - floors[g], reverse=True)[: max(short, 0)]:
        floors[g] += 1
    return floors


def _pick(names, q, rng):
    """q entries from `names`: whole copies first, then a random remainder without replacement."""
    names = list(names)
    reps, rem = divmod(int(q), len(names))
    out = names * reps
    if rem:
        out += [names[i] for i in rng.choice(len(names), rem, replace=False)]
    return out


def make_train_list(meta, mode, seed, n_total=None, weights=None, max_repeat=10.0, under_ref="rainy"):
    """Return (names, summary).  `meta` is the metadata DataFrame from prep."""
    rng = np.random.default_rng(seed)
    tr = meta[meta["split"] == "train"]
    by_g = {g: sorted(tr.loc[tr["group"] == g, "name"]) for g in GROUPS if (tr["group"] == g).any()}
    n_train = len(tr)
    n_total = int(n_total or n_train)

    if mode == "natural":
        names = _pick(sorted(tr["name"]), n_total, rng)
    elif mode == "over":
        quotas = group_quotas({g: len(v) for g, v in by_g.items()}, n_total, weights, max_repeat)
        names = []
        for g, q in quotas.items():
            names += _pick(by_g[g], q, rng)
    elif mode == "under":
        m = len(by_g[under_ref]) if isinstance(under_ref, str) else int(under_ref)
        unique = []
        for g, v in by_g.items():
            unique += [v[i] for i in rng.choice(len(v), min(len(v), m), replace=False)]
        names = _pick(sorted(unique), n_total, rng)
    else:
        raise ValueError(f"unknown mode {mode!r}")

    order = rng.permutation(len(names))
    names = [names[i] for i in order]
    g_of = dict(zip(meta["name"], meta["group"]))
    summary = {g: sum(1 for n in names if g_of[n] == g) for g in GROUPS}
    summary["entries"] = len(names)
    summary["unique"] = len(set(names))
    return names, summary
