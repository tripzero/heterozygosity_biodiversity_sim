"""
Measurements: heterozygosity, allele frequencies, fixed differences, operational
"species", trees (UPGMA / neighbor joining) and how tree-like / nested the data are.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from scipy.spatial.distance import squareform
from scipy.sparse.csgraph import connected_components

from .core import het_vector, distance_matrix


# --------------------------------------------------------------------------
# Allele-level helpers
# --------------------------------------------------------------------------
def allele_array(pop, alleles):
    """(n, 2, M) founder labels -> (n, 2, M) allele states."""
    M = pop.shape[2]
    return alleles[pop, np.arange(M)[None, None, :]]


def allele_counts(pop, alleles, n_alleles):
    """(n_alleles, M) counts of each allele among the 2n haplotypes of a group."""
    a = allele_array(pop, alleles).reshape(-1, pop.shape[2])
    return np.stack([(a == k).sum(0) for k in range(n_alleles)])


def group_freqs(pop, alleles, n_alleles):
    c = allele_counts(pop, alleles, n_alleles).astype(float)
    return c / c.sum(0, keepdims=True)


def frac_polymorphic(freqs, eps=0.0):
    """Fraction of founder-variable sites still polymorphic in a group."""
    return float((freqs.max(0) < 1.0 - eps).mean())


def expected_het(freqs):
    return float((1.0 - (freqs ** 2).sum(0)).mean())


def fixed_difference_fraction(fa, fb, eps=0.05):
    """Fraction of sites where group A and group B are each (nearly) fixed for different alleles."""
    ia = fa.argmax(0); ib = fb.argmax(0)
    fixed_a = fa.max(0) >= 1.0 - eps
    fixed_b = fb.max(0) >= 1.0 - eps
    return float((fixed_a & fixed_b & (ia != ib)).mean())


def mean_het(pop, alleles):
    return float(het_vector(pop, alleles).mean())


# --------------------------------------------------------------------------
# Operational species
# --------------------------------------------------------------------------
def operational_species(sample_pop, alleles, n_alleles, D=None, tau=0.25, min_size=5,
                        f_iso=0.02, eps=0.05):
    """
    Two-step operational species count on a sample of individuals.

    1. Genetic clusters: average-linkage (UPGMA) tree on allele-sharing distance,
       cut at distance tau; clusters with fewer than min_size members are ignored.
    2. Species: clusters are merged unless they differ by fixed (diagnostic) differences
       at >= f_iso of the founder-variable sites (nearly fixed = allele freq >= 1-eps).
       Species = connected components of the "not isolated" graph.

    Returns dict with n_clusters, n_species, the cluster-pair fixed-difference
    fractions and labels.
    """
    n = sample_pop.shape[0]
    if D is None:
        D = distance_matrix(sample_pop, alleles)
    if n < 2:
        return dict(n_clusters=1, n_species=1, fd=np.zeros((1, 1)), labels=np.zeros(n, int))
    Z = linkage(squareform(D, checks=False), method="average")
    lab = fcluster(Z, t=tau, criterion="distance")
    ids, counts = np.unique(lab, return_counts=True)
    big = ids[counts >= min_size]
    if len(big) == 0:
        return dict(n_clusters=0, n_species=1, fd=np.zeros((1, 1)), labels=lab)
    freqs = [group_freqs(sample_pop[lab == c], alleles, n_alleles) for c in big]
    k = len(big)
    fd = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            fd[i, j] = fd[j, i] = fixed_difference_fraction(freqs[i], freqs[j], eps)
    adj = (fd < f_iso).astype(int)
    ncomp, _ = connected_components(adj, directed=False)
    return dict(n_clusters=k, n_species=int(ncomp), fd=fd, labels=lab, cluster_ids=big)


def species_from_groups(freq_list, f_iso=0.02, eps=0.05):
    """Species count when the groups (e.g. demes) are given: merge groups lacking
    >= f_iso fixed differences.  Returns (n_species, pairwise fixed-difference matrix)."""
    k = len(freq_list)
    fd = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            fd[i, j] = fd[j, i] = fixed_difference_fraction(freq_list[i], freq_list[j], eps)
    ncomp, _ = connected_components((fd < f_iso).astype(int), directed=False)
    return int(ncomp), fd


# --------------------------------------------------------------------------
# Trees and tree-likeness
# --------------------------------------------------------------------------
def upgma(D):
    return linkage(squareform(D, checks=False), method="average")


def cophenetic_corr(D):
    if D.shape[0] < 3:
        return np.nan
    c, _ = cophenet(upgma(D), squareform(D, checks=False))
    return float(c)


def quartet_scores(D, n_quartets=4000, rng=None):
    """
    Four-point-condition summaries over random quartets.

    delta (Holland et al. 2002): (S1-S2)/(S1-S3) with S1>=S2>=S3 the three pairings'
        distance sums.  0 = perfectly tree-like quartet, 1 = maximal conflict (net-like).
    resolution: (S1-S3)/S1 = 2e/(P+2e) for a tree with internal branch e and pendant
        total P.  0 = star (no internal branch), larger = more nested structure.
    Returns medians of both.
    """
    rng = rng or np.random.default_rng(0)
    n = D.shape[0]
    if n < 4:
        return np.nan, np.nan
    q = np.array([rng.choice(n, 4, replace=False) for _ in range(n_quartets)])
    a, b, c, d = q.T
    s = np.stack([D[a, b] + D[c, d], D[a, c] + D[b, d], D[a, d] + D[b, c]], 1)
    s.sort(1)
    S3, S2, S1 = s[:, 0], s[:, 1], s[:, 2]
    rng_ = S1 - S3
    ok = rng_ > 1e-12
    delta = np.where(ok, (S1 - S2) / np.where(ok, rng_, 1), np.nan)
    res = np.where(S1 > 0, rng_ / np.where(S1 > 0, S1, 1), 0.0)
    return float(np.nanmedian(delta)) if ok.any() else np.nan, float(np.median(res))


def _fitch_steps(Z, states):
    """Fitch parsimony steps for each character on a binary tree given as a scipy linkage.
    states: (n_taxa, n_chars) small ints (< 8)."""
    n = states.shape[0]
    sets = np.zeros((2 * n - 1, states.shape[1]), dtype=np.uint8)
    sets[:n] = (1 << states).astype(np.uint8)
    steps = np.zeros(states.shape[1], dtype=np.int64)
    for i, (l, r, _, _) in enumerate(Z):
        a = sets[int(l)]; b = sets[int(r)]
        inter = a & b
        empty = inter == 0
        sets[n + i] = np.where(empty, a | b, inter)
        steps += empty
    return steps


def consistency_retention(states, Z, rng=None, null_reps=5):
    """
    Ensemble consistency index (CI) and retention index (RI) of the characters on tree Z,
    using parsimony-informative characters only, plus the same indices for a null in which
    each character's states are shuffled among taxa (same frequencies, no shared structure).
    """
    rng = rng or np.random.default_rng(0)
    n = states.shape[0]
    # parsimony-informative: at least two states each present in >= 2 taxa
    cnt = np.stack([(states == k).sum(0) for k in range(int(states.max()) + 1)])
    inf = (cnt >= 2).sum(0) >= 2
    if inf.sum() == 0:
        return dict(CI=np.nan, RI=np.nan, CI_null=np.nan, RI_null=np.nan, n_inf=0)
    st = states[:, inf]
    cnt = cnt[:, inf]
    m = ((cnt > 0).sum(0) - 1).sum()          # minimum possible steps
    g = (n - cnt.max(0)).sum()                 # maximum possible steps (star tree)

    def ci_ri(x):
        s = _fitch_steps(Z, x).sum()
        return m / s, (g - s) / (g - m) if g > m else np.nan

    ci, ri = ci_ri(st)
    nulls = []
    for _ in range(null_reps):
        sh = np.array([rng.permutation(col) for col in st.T]).T
        nulls.append(ci_ri(sh))
    nulls = np.array(nulls)
    return dict(CI=float(ci), RI=float(ri), CI_null=float(nulls[:, 0].mean()),
                RI_null=float(nulls[:, 1].mean()), n_inf=int(inf.sum()))


def haplotype_states(sample_pop, alleles, rng):
    """One randomly chosen haplotype per individual, as allele states (n, M)."""
    n, _, M = sample_pop.shape
    pick = rng.integers(0, 2, n)
    labs = sample_pop[np.arange(n), pick]
    return alleles[labs, np.arange(M)[None, :]]


def hamming_matrix(states):
    x = states.astype(np.int16)
    n = x.shape[0]
    D = np.zeros((n, n))
    for i in range(n):
        D[i] = (x != x[i]).mean(1)
    return D


def tree_summary(D, rng=None):
    """All distance-based tree-likeness summaries for one distance matrix."""
    delta, res = quartet_scores(D, rng=rng)
    off = D[np.triu_indices(D.shape[0], 1)]
    return dict(cophenetic=cophenetic_corr(D), delta=delta, resolution=res,
                mean_dist=float(off.mean()) if off.size else np.nan,
                cv_dist=float(off.std() / off.mean()) if off.size and off.mean() > 0 else np.nan)


def true_split_matrix(names):
    """For deme names that are binary fission paths ("0110"), the depth (number of shared
    split levels) of each pair's most recent common ancestor deme.  Larger = more recent
    common ancestry."""
    k = len(names)
    S = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            a, b = names[i], names[j]
            p = 0
            while p < min(len(a), len(b)) and a[p] == b[p]:
                p += 1
            S[i, j] = p
    return S


def clade_recovery(names, Z):
    """Fraction of the true fission clades (sets of demes sharing a name prefix, size >= 2,
    excluding the root) that appear as clades in the UPGMA tree Z."""
    n = len(names)
    # clusters in Z
    members = [frozenset([i]) for i in range(n)]
    found = set()
    for l, r, _, _ in Z:
        s = members[int(l)] | members[int(r)]
        members.append(s)
        found.add(s)
    L = max(len(x) for x in names)
    true = set()
    for depth in range(1, L):
        groups = {}
        for i, nm in enumerate(names):
            groups.setdefault(nm[:depth], []).append(i)
        for g in groups.values():
            if 2 <= len(g) < n:
                true.add(frozenset(g))
    if not true:
        return np.nan
    return float(sum(1 for t in true if t in found) / len(true))
