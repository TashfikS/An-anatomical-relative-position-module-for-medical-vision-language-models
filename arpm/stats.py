"""Statistics used in the paper (protocol section 5)."""
import math
import numpy as np


def wilson(k, n, z=1.959964):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def mcnemar_exact(a_correct, b_correct):
    """Two-sided exact McNemar on paired 0/1 vectors. Returns (b01, b10, p)."""
    from scipy.stats import binomtest
    a, b = np.asarray(a_correct, bool), np.asarray(b_correct, bool)
    n01 = int((~a & b).sum()); n10 = int((a & ~b).sum())
    if n01 + n10 == 0:
        return n01, n10, 1.0
    return n01, n10, float(binomtest(n10, n01 + n10, 0.5).pvalue)


def cluster_bootstrap_diff(a_correct, b_correct, clusters, n_boot=10000, seed=0):
    """Paired difference mean(a) - mean(b), CI by resampling clusters (subjects) with replacement."""
    a, b = np.asarray(a_correct, float), np.asarray(b_correct, float)
    cl = np.asarray(clusters)
    uniq, inv = np.unique(cl, return_inverse=True)
    sa = np.bincount(inv, a, len(uniq)); sb = np.bincount(inv, b, len(uniq)); cnt = np.bincount(inv, None, len(uniq))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), (n_boot, len(uniq)))
    diffs = (sa[idx].sum(1) - sb[idx].sum(1)) / cnt[idx].sum(1)
    return float(a.mean() - b.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def d4_consistency(groups, correct):
    """Fraction of 8-transform groups answered correctly under all 8 transforms."""
    g = np.asarray(groups); c = np.asarray(correct, bool)
    ok = [c[g == k].all() for k in np.unique(g) if (g == k).sum() == 8]
    return float(np.mean(ok)) if ok else float("nan"), len(ok)
