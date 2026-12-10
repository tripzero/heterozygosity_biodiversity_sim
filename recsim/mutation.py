"""
New mutations on top of the founders' variation.

Model
-----
Each marker of the genome carries one "gene window" of ``window_bp`` base pairs (default
10 kb) placed at that marker.  Inside a window there is no recombination (10 kb is about
0.01 cM), so a gene copy is fully described by
    (which founder copy it descends from at that marker,  the set of new mutations it carries).
Mutations follow the infinite-sites model: each new mutation hits a site never mutated
before, so every mutation is a new column.  Each gamete gets Poisson(u * window_bp * W) new
mutations (u = mutation rate per bp per generation, W = number of windows), each in a
uniformly chosen window.  Mutations are neutral.

Per-site results are scaled by the simulated sequence length L = window_bp * W and then
to the whole genome by genome_size_bp / L.

Storage per deme: ``mut`` (n, 2, S) uint8 derived-allele indicator for the S mutations
still segregating in the deme, ``mwin`` (S,) the window (marker index) of each and ``mr``
(S,) a random 64-bit id.  Mutations fixed in a deme move to ``fwin`` / ``fr`` (and stay
fixed: demes exchange no migrants when mutation is on).  Lost mutations are dropped.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _gamete_src(h0, h1, chrom_starts, positions, map_lens, free, out, src):
    n_chrom = chrom_starts.shape[0] - 1
    for c in range(n_chrom):
        s = chrom_starts[c]
        e = chrom_starts[c + 1]
        cur = np.random.randint(2)
        if free:
            for k in range(s, e):
                b = np.random.randint(2)
                out[k] = h0[k] if b == 0 else h1[k]
                src[k] = b
            continue
        map_len = map_lens[c]
        nx = np.random.poisson(map_len) if map_len > 0 else 0
        xs = np.sort(np.random.random(nx))
        p = 0
        for k in range(s, e):
            while p < nx and xs[p] < positions[k]:
                cur ^= 1
                p += 1
            out[k] = h0[k] if cur == 0 else h1[k]
            src[k] = cur


@njit(cache=True)
def _reproduce_src(parents, sexes, n_off, chrom_starts, positions, map_lens, free):
    """Random mating with two sexes; also returns each offspring's parents and, per marker,
    which homolog of that parent it inherited (needed to carry new mutations)."""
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
    src = np.empty((n_off, 2, M), dtype=np.uint8)
    par = np.empty((n_off, 2), dtype=np.int64)
    if nf == 0 or nm == 0:
        return out[:0], src[:0], par[:0]
    for i in range(n_off):
        mo = fem[np.random.randint(nf)]
        fa = mal[np.random.randint(nm)]
        par[i, 0] = mo; par[i, 1] = fa
        _gamete_src(parents[mo, 0], parents[mo, 1], chrom_starts, positions, map_lens, free,
                    out[i, 0], src[i, 0])
        _gamete_src(parents[fa, 0], parents[fa, 1], chrom_starts, positions, map_lens, free,
                    out[i, 1], src[i, 1])
    return out, src, par


class MutModel:
    def __init__(self, rate, window_bp, windows, genome_size_bp, rng):
        self.rate = float(rate)
        self.window_bp = float(window_bp)
        self.windows = np.asarray(windows, dtype=np.int64)       # marker indices with a window
        self.L = self.window_bp * len(self.windows)               # simulated bp
        self.U = self.rate * self.L                               # new mutations per gamete
        self.scale = genome_size_bp / self.L
        self.rng = rng


def init_deme(deme):
    n = deme.n
    deme.mut = np.zeros((n, 2, 0), np.uint8)
    deme.mwin = np.zeros(0, np.int64)
    deme.mr = np.zeros(0, np.uint64)
    deme.fwin = np.zeros(0, np.int64)
    deme.fr = np.zeros(0, np.uint64)


def copy_into(child, parent, sel):
    child.mut = parent.mut[sel].copy()
    child.mwin = parent.mwin.copy(); child.mr = parent.mr.copy()
    child.fwin = parent.fwin.copy(); child.fr = parent.fr.copy()
    gc(child)


def gc(deme):
    """Drop mutations lost in the deme; move fixed ones to the deme's fixed list."""
    if deme.mut.shape[2] == 0:
        return
    c = deme.mut.sum((0, 1), dtype=np.int64)
    full = 2 * deme.mut.shape[0]
    fixed = c == full
    keep = (c > 0) & ~fixed
    if fixed.any():
        deme.fwin = np.concatenate([deme.fwin, deme.mwin[fixed]])
        deme.fr = np.concatenate([deme.fr, deme.mr[fixed]])
    if not keep.all():
        deme.mut = np.ascontiguousarray(deme.mut[:, :, keep])
        deme.mwin = deme.mwin[keep]; deme.mr = deme.mr[keep]


def step(deme, founders, gcfg, mm: MutModel, n_off, rng):
    map_lens = gcfg.map_array()
    off, src, par = _reproduce_src(deme.pop, deme.sexes, n_off, founders.chrom_starts,
                                   founders.positions, map_lens, gcfg.free_recombination)
    made = off.shape[0]
    S = deme.mut.shape[2]
    if S:
        cols = np.arange(S)[None, :]
        m0 = deme.mut[par[:, 0:1], src[:, 0, :][:, deme.mwin], cols]
        m1 = deme.mut[par[:, 1:2], src[:, 1, :][:, deme.mwin], cols]
        mut = np.stack([m0, m1], axis=1)
    else:
        mut = np.zeros((made, 2, 0), np.uint8)
    k = rng.poisson(mm.U, size=(made, 2))
    T = int(k.sum())
    if T:
        who = np.repeat(np.arange(made * 2), k.ravel())
        new = np.zeros((made * 2, T), np.uint8)
        new[who, np.arange(T)] = 1
        mut = np.concatenate([mut, new.reshape(made, 2, T)], axis=2)
        deme.mwin = np.concatenate([deme.mwin, mm.windows[rng.integers(len(mm.windows), size=T)]])
        deme.mr = np.concatenate([deme.mr, rng.integers(1, 2**63 - 1, size=T, dtype=np.int64).astype(np.uint64)])
    deme.pop = off
    deme.mut = mut
    gc(deme)
    return made


# --------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------
_LABEL_MULT = np.uint64(0x9E3779B97F4A7C15)


def _gene_hashes(deme, mm, take):
    """(2*take, W) hash of each sampled gene copy at each window, and the label-only
    version (founder copy only)."""
    W = len(mm.windows)
    pos = np.full(deme.pop.shape[2], -1, np.int64); pos[mm.windows] = np.arange(W)
    lab = deme.pop[:take][:, :, mm.windows].reshape(-1, W).astype(np.uint64)
    H = (lab + np.uint64(1)) * _LABEL_MULT
    mut = deme.mut[:take].reshape(2 * take, deme.mut.shape[2])
    if mut.shape[1]:
        wi = pos[deme.mwin]
        order = np.argsort(wi, kind="stable")
        ws = wi[order]
        starts = np.r_[0, np.nonzero(np.diff(ws))[0] + 1]
        contrib = mut[:, order].astype(np.uint64) * deme.mr[order][None, :]
        H[:, ws[starts]] += np.add.reduceat(contrib, starts, axis=1)
    if len(deme.fr):
        hf = np.zeros(W, np.uint64)
        np.add.at(hf, pos[deme.fwin], deme.fr)
        H += hf[None, :]
    return H, lab


def _n_distinct(H):
    S = np.sort(H, axis=0)
    return 1 + (np.diff(S, axis=0) != 0).sum(0)


def _pairwise_l1_mean(P):
    """Mean over pairs of rows of sum_c |P[i,c] - P[j,c]|, via sorting each column."""
    k = P.shape[0]
    if k < 2 or P.shape[1] == 0:
        return 0.0
    Sx = np.sort(P, axis=0)
    w = (2 * np.arange(k) - k + 1)[:, None]
    return float((Sx * w).sum() / (k * (k - 1) / 2))


def measure(demes, mm: MutModel, per_deme_sample=100):
    rec = {}
    L = mm.L
    seg = [d.mut.shape[2] for d in demes]
    rec["mut_seg_per_deme"] = float(np.mean(seg))
    het = []
    for d in demes:
        if d.mut.shape[2]:
            m = d.mut[:200]
            het.append(float((m[:, 0, :] != m[:, 1, :]).sum(1).mean()) / L)
        else:
            het.append(0.0)
    rec["mut_het_site_within"] = float(np.mean(het))
    nfix = np.array([len(d.fr) for d in demes], float)
    rec["mut_fixed_per_site"] = float(nfix.mean() / L)
    rec["mut_fixed_genome"] = float(nfix.mean() * mm.scale)
    hi = []
    for d in demes:
        f = d.mut.mean((0, 1)) if d.mut.shape[2] else np.zeros(0)
        hi.append((int((f >= 0.5).sum()) + len(d.fr)))
    rec["mut_highfreq_per_site"] = float(np.mean(hi) / L)
    # divergence between demes from new mutations (per site): mean pairwise sum |p_i - p_j| / L
    if len(demes) > 1:
        ids = np.concatenate([np.concatenate([d.mr, d.fr]) for d in demes])
        if len(ids):
            u, inv = np.unique(ids, return_inverse=True)
            P = np.zeros((len(demes), len(u)), np.float32)
            o = 0
            for i, d in enumerate(demes):
                f = d.mut.mean((0, 1)) if d.mut.shape[2] else np.zeros(0)
                n1 = len(d.mr); n2 = len(d.fr)
                P[i, inv[o:o + n1]] = f
                P[i, inv[o + n1:o + n1 + n2]] = 1.0
                o += n1 + n2
            rec["mut_div_between"] = _pairwise_l1_mean(P) / L
            # fixed differences: fixed in one deme, absent in the other
            F = (P >= 0.95).astype(np.float32); A = (P <= 0.05).astype(np.float32)
            fd = (F @ A.T + A @ F.T)
            iu = np.triu_indices(len(demes), 1)
            rec["mut_fixed_diff_between"] = float(fd[iu].mean() / L)
        else:
            rec["mut_div_between"] = 0.0
            rec["mut_fixed_diff_between"] = 0.0
    # alleles per gene (window): per deme (species) and across all demes (the kind)
    take = per_deme_sample if len(demes) > 1 else 4 * per_deme_sample
    Hs, Ls = [], []
    per_mut, per_lab = [], []
    for d in demes:
        t = min(take, d.n)
        H, lab = _gene_hashes(d, mm, t)
        Hs.append(H); Ls.append(lab)
        per_mut.append(_n_distinct(H).mean()); per_lab.append(_n_distinct(lab).mean())
    Hall = np.concatenate(Hs); Lall = np.concatenate(Ls)
    dm = _n_distinct(Hall); dl = _n_distinct(Lall)
    rec["genes_alleles_kind"] = float(dm.mean())
    rec["genes_alleles_kind_max"] = float(dm.max())
    rec["genes_alleles_kind_p99"] = float(np.percentile(dm, 99))
    rec["genes_alleles_kind_founder_only"] = float(dl.mean())
    rec["genes_alleles_lineage"] = float(np.mean(per_mut))
    rec["genes_alleles_lineage_founder_only"] = float(np.mean(per_lab))
    rec["genes_copies_sampled"] = int(Hall.shape[0])
    return rec
