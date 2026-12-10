"""
Core engine: founders, meiosis with crossing-over and independent assortment,
and Wright-Fisher style reproduction inside isolated or connected demes.

Representation
--------------
Every descendant genome is a mosaic of the 4 founder haplotypes
(male: 0, 1; female: 2, 3), because there is no mutation.  So each simulated
haplotype is stored as an array of *founder labels* (uint8, 0..3), one per
marker site.  The actual allele at a site is looked up from the founder
allele table ``alleles[label, site]``.

Only sites that are variable among the 4 founder haplotypes are simulated
("marker sites").  A site that is identical in all four founders can never
contribute a difference, so leaving it out changes nothing.  The real number of
variable sites in the genome (set by founder heterozygosity and genome size) only
sets how many real sites each marker stands for; see ``GenomeConfig``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass
class GenomeConfig:
    n_chrom: int = 20                 # number of chromosomes (haploid count)
    markers_per_chrom: int = 500      # simulated variable sites per chromosome
    map_length_M: float = 1.0         # genetic map length per chromosome (Morgans)
    free_recombination: bool = False  # True: every marker assorts independently (r = 0.5)
    allele_model: str = "biallelic"   # "biallelic" (random 0/1 per founder haplotype)
                                      # or "four_allele" (all 4 founder haplotypes distinct)
    founder_het: float = 0.01         # fraction of genome sites heterozygous in EACH founder
    genome_size_bp: float = 1.0e9     # sites in the genome (sets absolute counts only)
    map_lengths_M: tuple = None       # optional per-chromosome map lengths (Morgans); overrides
                                      # map_length_M and n_chrom when given
    label: str = ""                   # e.g. "mouse-like"

    def __post_init__(self):
        if self.map_lengths_M is not None:
            self.map_lengths_M = tuple(float(x) for x in self.map_lengths_M)
            self.n_chrom = len(self.map_lengths_M)

    def map_array(self):
        if self.map_lengths_M is not None:
            return np.array(self.map_lengths_M, dtype=np.float64)
        return np.full(self.n_chrom, 0.0 if self.free_recombination else float(self.map_length_M))

    @property
    def n_markers(self) -> int:
        return self.n_chrom * self.markers_per_chrom

    def p_het_given_variable(self) -> float:
        """P(a founder is heterozygous at a site | site variable among the 4 founder haplotypes)."""
        if self.allele_model == "four_allele":
            return 1.0
        # 4 iid Bernoulli(0.5) haplotypes, conditioned on not all equal
        return 0.5 / (1.0 - 2.0 / 16.0)

    def real_variable_sites(self) -> float:
        """Number of real genome sites variable among the founders implied by founder_het."""
        return self.founder_het * self.genome_size_bp / self.p_het_given_variable()

    def real_sites_per_marker(self) -> float:
        return self.real_variable_sites() / self.n_markers


@dataclass
class Founders:
    alleles: np.ndarray        # (4, M) uint8 allele state of each founder haplotype
    chrom_starts: np.ndarray   # (n_chrom+1,) int64 marker index where each chromosome starts
    positions: np.ndarray      # (M,) float64 position of each marker within its chromosome, in [0,1)
    n_alleles: int


def make_founders(cfg: GenomeConfig, rng: np.random.Generator) -> Founders:
    M = cfg.n_markers
    if cfg.allele_model == "four_allele":
        alleles = np.tile(np.arange(4, dtype=np.uint8)[:, None], (1, M))
        n_alleles = 4
    else:
        alleles = rng.integers(0, 2, size=(4, M), dtype=np.uint8)
        # condition on the site being variable among the 4 founder haplotypes
        bad = (alleles.min(0) == alleles.max(0))
        while bad.any():
            alleles[:, bad] = rng.integers(0, 2, size=(4, int(bad.sum())), dtype=np.uint8)
            bad = (alleles.min(0) == alleles.max(0))
        n_alleles = 2
    chrom_starts = np.arange(cfg.n_chrom + 1, dtype=np.int64) * cfg.markers_per_chrom
    positions = np.empty(M)
    for c in range(cfg.n_chrom):
        s, e = chrom_starts[c], chrom_starts[c + 1]
        positions[s:e] = np.sort(rng.random(e - s))
    return Founders(alleles, chrom_starts, positions, n_alleles)


def founder_pair(M: int) -> np.ndarray:
    """The founding pair as label arrays: (2 individuals, 2 haplotypes, M)."""
    pop = np.empty((2, 2, M), dtype=np.uint8)
    pop[0, 0, :] = 0; pop[0, 1, :] = 1   # male
    pop[1, 0, :] = 2; pop[1, 1, :] = 3   # female
    return pop


# --------------------------------------------------------------------------
# Numba kernels
# --------------------------------------------------------------------------
@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _gamete(h0, h1, chrom_starts, positions, map_lens, free, out):
    """One meiosis: independent assortment of chromosomes + Poisson crossovers."""
    n_chrom = chrom_starts.shape[0] - 1
    for c in range(n_chrom):
        s = chrom_starts[c]
        e = chrom_starts[c + 1]
        cur = np.random.randint(2)              # which homolog starts (independent assortment)
        if free:
            for k in range(s, e):
                out[k] = h0[k] if np.random.randint(2) == 0 else h1[k]
            continue
        map_len = map_lens[c]
        nx = np.random.poisson(map_len) if map_len > 0 else 0
        if nx == 0:
            for k in range(s, e):
                out[k] = h0[k] if cur == 0 else h1[k]
            continue
        xs = np.sort(np.random.random(nx))
        p = 0
        for k in range(s, e):
            while p < nx and xs[p] < positions[k]:
                cur ^= 1
                p += 1
            out[k] = h0[k] if cur == 0 else h1[k]


@njit(cache=True)
def _ind_het(ind, alleles):
    """Fraction of founder-variable sites where an individual's two haplotypes differ."""
    M = ind.shape[1]
    d = 0
    for k in range(M):
        if alleles[ind[0, k], k] != alleles[ind[1, k], k]:
            d += 1
    return d / M


@njit(cache=True)
def _pair_dist(a, b, alleles):
    """Allele-sharing distance between two diploids (0 identical .. 1 no shared alleles)."""
    M = a.shape[1]
    tot = 0.0
    for k in range(M):
        a0 = alleles[a[0, k], k]; a1 = alleles[a[1, k], k]
        b0 = alleles[b[0, k], k]; b1 = alleles[b[1, k], k]
        s1 = (a0 == b0) + (a1 == b1)
        s2 = (a0 == b1) + (a1 == b0)
        sh = s1 if s1 > s2 else s2
        tot += 1.0 - sh / 2.0
    return tot / M


@njit(cache=True)
def _reproduce(parents, sexes, n_off, alleles, chrom_starts, positions, map_lens, free,
               d_max, max_tries, het_crit, het_sel):
    """
    Wright-Fisher reproduction with separate sexes.
    Each offspring draws a random mother and a random father (with replacement).
    Optional:
      d_max  > 0 : mating only between parents whose distance <= d_max (assortative /
                   reproductive-isolation-by-distance model).
      het_sel > 0: viability of an offspring is exp(-het_sel * max(0, H - het_crit)/het_crit),
                   a penalty on extreme within-individual divergence (hybrid-like genomes).
    Returns offspring array and number actually produced (may be < n_off if mating fails).
    """
    M = parents.shape[2]
    n_par = parents.shape[0]
    fem = np.empty(n_par, dtype=np.int64); mal = np.empty(n_par, dtype=np.int64)
    nf = 0; nm = 0
    for i in range(n_par):
        if sexes[i] == 1:
            fem[nf] = i; nf += 1
        else:
            mal[nm] = i; nm += 1
    out = np.empty((n_off, 2, M), dtype=np.uint8)
    if nf == 0 or nm == 0:
        return out, 0
    made = 0
    attempts = 0
    limit = n_off * max_tries * 4 + 100
    while made < n_off and attempts < limit:
        attempts += 1
        mo = fem[np.random.randint(nf)]
        fa = mal[np.random.randint(nm)]
        if d_max > 0.0:
            ok = False
            for t in range(max_tries):
                if _pair_dist(parents[mo], parents[fa], alleles) <= d_max:
                    ok = True
                    break
                fa = mal[np.random.randint(nm)]
            if not ok:
                continue
        _gamete(parents[mo, 0], parents[mo, 1], chrom_starts, positions, map_lens, free, out[made, 0])
        _gamete(parents[fa, 0], parents[fa, 1], chrom_starts, positions, map_lens, free, out[made, 1])
        if het_sel > 0.0:
            h = _ind_het(out[made], alleles)
            if h > het_crit:
                w = math.exp(-het_sel * (h - het_crit) / het_crit)
                if np.random.random() > w:
                    continue
        made += 1
    return out, made


@njit(cache=True, parallel=True)
def het_vector(pop, alleles):
    n = pop.shape[0]
    out = np.empty(n)
    for i in prange(n):
        out[i] = _ind_het(pop[i], alleles)
    return out


@njit(cache=True, parallel=True)
def distance_matrix(pop, alleles):
    """Pairwise allele-sharing distance matrix for a sample of individuals."""
    n = pop.shape[0]
    D = np.zeros((n, n))
    for i in prange(n):
        for j in range(i + 1, n):
            d = _pair_dist(pop[i], pop[j], alleles)
            D[i, j] = d
    for i in range(n):
        for j in range(i + 1, n):
            D[j, i] = D[i, j]
    return D


# --------------------------------------------------------------------------
# Python-level helpers
# --------------------------------------------------------------------------
def seed_numba(seed: int):
    _seed(int(seed) % (2**31 - 1))


@dataclass
class Deme:
    pop: np.ndarray            # (n, 2, M) uint8 founder labels
    sexes: np.ndarray          # (n,) int8, 1 = female, 0 = male
    target: int                # carrying capacity of this deme
    name: str = "root"         # binary path in a fission tree, e.g. "0110"
    born: int = 0              # generation the deme was founded
    # new mutations (see mutation.py); None when mutation is off
    mut: object = None
    mwin: object = None
    mr: object = None
    fwin: object = None
    fr: object = None

    @property
    def n(self):
        return self.pop.shape[0]


def alternate_sexes(n: int, rng: np.random.Generator) -> np.ndarray:
    s = (np.arange(n) % 2).astype(np.int8)
    rng.shuffle(s)
    return s


def next_size(n: int, target: int, growth: float) -> int:
    return int(min(target, max(2, math.ceil(n * growth))))


def step_deme(deme: Deme, founders: Founders, cfg: GenomeConfig, growth: float,
              rng: np.random.Generator, d_max=0.0, max_tries=20, het_crit=1.0, het_sel=0.0):
    n_off = next_size(deme.n, deme.target, growth)
    map_lens = cfg.map_array()
    off, made = _reproduce(deme.pop, deme.sexes, n_off, founders.alleles, founders.chrom_starts,
                           founders.positions, map_lens, cfg.free_recombination,
                           float(d_max), int(max_tries), float(het_crit), float(het_sel))
    off = off[:made]
    deme.pop = off
    deme.sexes = alternate_sexes(made, rng)
    return made


def split_deme(deme: Deme, n_found: int, rng: np.random.Generator, gen: int):
    """Binary fission: two daughter demes, each founded by n_found individuals drawn
    without replacement (if possible) from the parent deme."""
    idx = rng.permutation(deme.n)
    if deme.n >= 2 * n_found:
        a, b = idx[:n_found], idx[n_found:2 * n_found]
    else:
        half = max(2, deme.n // 2)
        a, b = idx[:half], idx[half:] if deme.n - half >= 2 else idx[:half]
    kids = []
    for tag, sel in (("0", a), ("1", b)):
        k = Deme(deme.pop[sel].copy(), alternate_sexes(len(sel), rng), deme.target,
                 deme.name + tag, gen)
        if deme.mut is not None:
            from . import mutation
            mutation.copy_into(k, deme, sel)
        kids.append(k)
    return kids


def found_deme(source: Deme, n_found: int, target: int, name: str, rng, gen: int) -> Deme:
    sel = rng.choice(source.n, size=min(n_found, source.n), replace=False)
    k = Deme(source.pop[sel].copy(), alternate_sexes(len(sel), rng), target, name, gen)
    if source.mut is not None:
        from . import mutation
        mutation.copy_into(k, source, sel)
    return k


def migrate(demes, m: float, rng: np.random.Generator):
    """Island-model migration: each individual moves to a random other deme with prob m."""
    if m <= 0 or len(demes) < 2:
        return
    for i, d in enumerate(demes):
        movers = np.nonzero(rng.random(d.n) < m)[0]
        for k in movers:
            j = rng.integers(len(demes) - 1)
            j = j + 1 if j >= i else j
            # swap individual k of deme i with a random individual of deme j
            kk = rng.integers(demes[j].n)
            tmp = d.pop[k].copy()
            d.pop[k] = demes[j].pop[kk]
            demes[j].pop[kk] = tmp
