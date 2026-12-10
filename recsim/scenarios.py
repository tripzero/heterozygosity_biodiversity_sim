"""
Scenario runner.

Scenarios (all start from ONE founding pair and use no mutation):

  panmictic     one randomly mating population growing from 2 to K.
  star          grows together for g_split generations, then splits all at once into
                n_demes isolated demes (each founded by n_found individuals, regrowing to
                deme_size).  A "simultaneous radiation".
  hierarchical  binary fission: the population splits in two at first_split, and every
                deme splits again every split_interval generations, n_levels times,
                giving 2**n_levels demes whose true history is a nested tree.

Options in all scenarios: island migration m between demes, assortative mating
(d_max: no offspring from parents more distant than d_max), and a viability penalty on
very high within-individual heterozygosity (het_crit, het_sel).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np

from . import core
from .core import GenomeConfig, Deme
from . import metrics as mt
from . import mutation


@dataclass
class SimConfig:
    genome: GenomeConfig = field(default_factory=GenomeConfig)
    scenario: str = "panmictic"
    n_generations: int = 200
    growth: float = 2.0            # per-generation growth factor until carrying capacity
    K: int = 500                   # panmictic carrying capacity
    # star
    g_split: int = 3
    n_demes: int = 16
    # hierarchical
    first_split: int = 3
    split_interval: int = 10
    n_levels: int = 4
    # demes
    deme_size: int = 50
    n_found: int = 10
    m: float = 0.0
    # optional selection / isolation
    d_max: float = 0.0
    assort_start: int = 2          # generation from which d_max applies (the founders must mate)
    het_crit: float = 1.0
    het_sel: float = 0.0
    # new mutations (infinite sites, neutral; see mutation.py).  0 = recombination only.
    mut_rate: float = 0.0          # per bp per generation
    mut_window_bp: float = 1e4     # length of the gene window at each marker
    mut_windows: int = None        # number of markers carrying a window (None = all)
    # measurement
    checkpoints: list = None
    sample_total: int = 160
    tau: float = 0.25
    min_size: int = 4
    f_iso: float = 0.02
    eps: float = 0.05
    trees_at: list = None          # generations at which to keep full distance matrices
    seed: int = 1
    verbose: bool = False


def default_checkpoints(n_gen, n=40):
    pts = set(range(0, min(n_gen, 10) + 1))
    pts |= set(np.unique(np.round(np.geomspace(1, max(n_gen, 1), n)).astype(int)).tolist())
    return sorted(p for p in pts if p <= n_gen)


def _sample(demes, total, rng):
    """Sample individuals spread evenly over demes. Returns pop array and deme index."""
    k = len(demes)
    per = max(1, total // k)
    pops, idx = [], []
    for i, d in enumerate(demes):
        take = min(per, d.n)
        sel = rng.choice(d.n, take, replace=False)
        pops.append(d.pop[sel]); idx += [i] * take
    return np.concatenate(pops), np.array(idx)


def measure(gen, demes, founders, cfg: SimConfig, rng, H0, keep_matrix=False, mm=None):
    al, na = founders.alleles, founders.n_alleles
    rec = dict(gen=gen, n_demes=len(demes), N=int(sum(d.n for d in demes)))
    if mm is not None:
        rec.update(mutation.measure(demes, mm))
    freqs = [mt.group_freqs(d.pop, al, na) for d in demes]
    allpop = np.concatenate([d.pop for d in demes])
    gf = mt.group_freqs(allpop, al, na)
    rec["poly_total"] = mt.frac_polymorphic(gf)                         # any variation left anywhere
    rec["poly_within"] = float(np.mean([mt.frac_polymorphic(f) for f in freqs]))
    rec["He_within"] = float(np.mean([mt.expected_het(f) for f in freqs]))
    rec["He_total"] = mt.expected_het(gf)
    sp, idx = _sample(demes, cfg.sample_total, rng)
    rec["H_obs"] = mt.mean_het(sp, al) / H0                             # relative to founders
    rec["H_obs_within"] = float(np.mean([mt.mean_het(d.pop[:200], al) for d in demes])) / H0
    # species
    D = core.distance_matrix(sp, al)
    os_ = mt.operational_species(sp, al, na, D=D, tau=cfg.tau, min_size=cfg.min_size,
                                 f_iso=cfg.f_iso, eps=cfg.eps)
    rec["n_clusters"] = os_["n_clusters"]
    rec["n_species_sample"] = os_["n_species"]
    if len(demes) > 1:
        nsd, fd = mt.species_from_groups(freqs, cfg.f_iso, cfg.eps)
        rec["n_species_demes"] = nsd
        iu = np.triu_indices(len(demes), 1)
        rec["fixed_diff_mean"] = float(fd[iu].mean())
        rec["fixed_diff_max"] = float(fd[iu].max())
        rec["frac_pairs_isolated"] = float((fd[iu] >= cfg.f_iso).mean())
    else:
        rec["frac_pairs_isolated"] = 0.0
        rec["n_species_demes"] = 1
        rec["fixed_diff_mean"] = 0.0
        rec["fixed_diff_max"] = 0.0
    # tree-likeness among individuals (diploid allele-sharing distance)
    ts = mt.tree_summary(D, rng)
    rec.update({f"ind_{k}": v for k, v in ts.items()})
    hs = mt.haplotype_states(sp, al, rng)
    Zh = mt.upgma(mt.hamming_matrix(hs))
    cr = mt.consistency_retention(hs, Zh, rng)
    rec.update({f"ind_{k}": v for k, v in cr.items()})
    # deme-level trees
    if len(demes) >= 4:
        k = len(demes)
        Dd = np.zeros((k, k))
        for i in range(k):
            for j in range(i + 1, k):
                Dd[i, j] = Dd[j, i] = 0.5 * np.abs(freqs[i] - freqs[j]).sum(0).mean()
        ts = mt.tree_summary(Dd, rng)
        rec.update({f"deme_{k_}": v for k_, v in ts.items()})
        cons = np.stack([f.argmax(0) for f in freqs])
        Zd = mt.upgma(Dd)
        cr = mt.consistency_retention(cons, Zd, rng)
        rec.update({f"deme_{k_}": v for k_, v in cr.items()})
        names = [d.name for d in demes]
        if cfg.scenario == "hierarchical" and len(set(len(x) for x in names)) >= 1 and len(names[0]) > 0:
            S = mt.true_split_matrix(names)
            iu = np.triu_indices(k, 1)
            if np.std(S[iu]) > 0 and np.std(Dd[iu]) > 0:
                rec["deme_true_tree_corr"] = float(-np.corrcoef(S[iu], Dd[iu])[0, 1])
            else:
                rec["deme_true_tree_corr"] = np.nan
            rec["deme_clade_recovery"] = mt.clade_recovery(names, Zd)
        if keep_matrix:
            rec["_Dd"] = Dd
            rec["_deme_names"] = [d.name for d in demes]
    if keep_matrix:
        rec["_D"] = D
        rec["_sample_deme"] = idx
        rec["_sample_names"] = [demes[i].name for i in idx]
    return rec


def run(cfg: SimConfig):
    t0 = time.time()
    rng = np.random.default_rng(cfg.seed)
    core.seed_numba(cfg.seed * 7919 + 13)
    G = cfg.genome
    founders = core.make_founders(G, rng)
    al = founders.alleles
    pop0 = core.founder_pair(G.n_markers)
    H0 = float(core.het_vector(pop0, al).mean())
    target0 = cfg.K if cfg.scenario == "panmictic" else cfg.deme_size
    if cfg.scenario == "star":
        target0 = max(cfg.deme_size, cfg.n_demes * cfg.n_found)
    demes = [Deme(pop0, np.array([0, 1], dtype=np.int8), target0, "", 0)]
    mm = None
    if cfg.mut_rate > 0:
        if cfg.m > 0 or cfg.d_max > 0 or cfg.het_sel > 0:
            raise ValueError("mutation is implemented for isolated demes with random mating only")
        M = G.n_markers
        if cfg.mut_windows and cfg.mut_windows < M:
            win = np.sort(rng.choice(M, cfg.mut_windows, replace=False))
        else:
            win = np.arange(M)
        mm = mutation.MutModel(cfg.mut_rate, cfg.mut_window_bp, win, G.genome_size_bp, rng)
        mutation.init_deme(demes[0])
    cps = cfg.checkpoints or default_checkpoints(cfg.n_generations)
    cps = set(cps)
    trees_at = set(cfg.trees_at or [])
    history = []
    snapshots = {}
    extinct = False
    for gen in range(cfg.n_generations + 1):
        if gen in cps or gen in trees_at:
            rec = measure(gen, demes, founders, cfg, rng, H0, keep_matrix=gen in trees_at, mm=mm)
            if gen in trees_at:
                snapshots[gen] = {k: rec.pop(k) for k in list(rec) if k.startswith("_")}
            history.append(rec)
            if cfg.verbose:
                print(f"gen {gen:6d} demes {rec['n_demes']:4d} N {rec['N']:6d} "
                      f"H {rec['H_obs']:.3f} poly {rec['poly_total']:.3f} "
                      f"spp(demes) {rec['n_species_demes']} spp(sample) {rec['n_species_sample']}",
                      flush=True)
        if gen == cfg.n_generations:
            break
        # --- demographic events at the start of this generation ---
        if cfg.scenario == "star" and gen == cfg.g_split and len(demes) == 1:
            src = demes[0]
            demes = [core.found_deme(src, cfg.n_found, cfg.deme_size, f"{i:03d}", rng, gen)
                     for i in range(cfg.n_demes)]
        if cfg.scenario == "hierarchical":
            if gen >= cfg.first_split and (gen - cfg.first_split) % cfg.split_interval == 0:
                level = (gen - cfg.first_split) // cfg.split_interval
                if level < cfg.n_levels:
                    new = []
                    for d in demes:
                        new += core.split_deme(d, cfg.n_found, rng, gen)
                    demes = new
        core.migrate(demes, cfg.m, rng)
        # --- reproduction ---
        for d in demes:
            if mm is not None:
                n_off = core.next_size(d.n, d.target, cfg.growth)
                mutation.step(d, founders, G, mm, n_off, rng)
                d.sexes = core.alternate_sexes(d.n, rng)
                continue
            dm = cfg.d_max if gen >= cfg.assort_start else 0.0
            core.step_deme(d, founders, G, cfg.growth, rng, dm, 20, cfg.het_crit, cfg.het_sel)
        demes = [d for d in demes if d.n >= 2]
        if not demes:
            extinct = True
            break
    extra = {}
    if mm is not None:
        extra = dict(mut_L_sim_bp=mm.L, mut_U_per_gamete=mm.U, mut_n_windows=len(mm.windows))
    return dict(config=_cfg_dict(cfg), history=history, snapshots=snapshots, H0=H0, **extra,
                extinct=extinct, runtime_s=time.time() - t0)


def _cfg_dict(cfg):
    d = asdict(cfg)
    d["genome"]["real_variable_sites"] = cfg.genome.real_variable_sites()
    d["genome"]["real_sites_per_marker"] = cfg.genome.real_sites_per_marker()
    return d
