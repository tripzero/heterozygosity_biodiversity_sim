"""
Run the main experiments in parallel and save results under results/.

    python3 run_experiments.py            # all experiments
    python3 run_experiments.py star hier  # only some (names below)

Experiments
  panmictic   one population, K = 100 and 1000, to 6,250 generations
  star        16 isolated demes founded at generation 3, deme size 25..400
  hier        32 demes from 5 rounds of binary fission, split interval 2..60 generations
  recomb      recombination sweep (map length 0 .. free) on the star and hier designs
  density     marker-density check (results should not depend on it)
  alleles     4-allele founders (every founder haplotype distinct) vs biallelic
  assortative panmictic with mating only between parents closer than d_max
  hetsel      panmictic with a viability penalty on very high individual heterozygosity
  cat         Jeanson-style cat kind: 2% founder heterozygosity, cat genome and map, 4,365 years
              (2 / 3.8 / 5 yr per generation = 2,183 / 1,149 / 873 generations); 37 or 32 lineages
  species     mouse-like and elephant-like genomes run for 4,500 years each
              (elephant 25 yr/generation = 180 generations; mouse 0.72 yr = 6,250 generations)
  elephant50  elephant-like genome, 50 isolated herds founded at generation 3 (one per fossil
              Elephantidae species), herd size 50..200, 180 generations = 4,500 years

With new mutations (results in results/mut_*; the recombination-only results are untouched):
  mut_cat      the cat-kind runs again, with the cat germline mutation rate 0.86e-8 per bp
               per generation (Wang et al. 2022)
  mut_species  mouse (5.4e-9, Uchimura et al. 2015) and elephant (1.26e-8, proxy: Palkopoulou
               et al. 2018's assumed 0.406e-9 per year x 31-year generation)
  mut_rates    37 cat lineages of 150 at 10x, 100x, 1,000x and 10,000x the cat rate, to see what
               rate gives dozens or thousands of versions per gene
"""
import os
import sys
import json
import copy
from multiprocessing import Pool

os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np

from recsim.core import GenomeConfig
from recsim.scenarios import SimConfig, run, default_checkpoints
from recsim.genomes import mouse_like, elephant_like, cat_like

MU = {"cat": 0.86e-8, "mouse": 5.4e-9, "elephant": 1.26e-8}
MUT_WINDOWS = 500        # 10-kb gene windows at 500 random markers (5 Mb simulated sequence)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BASE_G = dict(n_chrom=20, markers_per_chrom=100, map_length_M=1.0)


def G(**kw):
    d = dict(BASE_G); d.update(kw)
    return GenomeConfig(**d)


def jobs_for(name):
    J = []
    if name == "panmictic":
        for K in (100, 1000):
            for s in range(3):
                J.append((name, f"K{K}_s{s}", SimConfig(genome=G(), scenario="panmictic", K=K,
                          n_generations=6250, seed=100 + s,
                          trees_at=[5, 50, 500] if s == 0 else None)))
    if name == "star":
        for n in (25, 50, 100, 200, 400):
            ng = min(3500, 8 * n + 60)
            for s in range(3):
                J.append((name, f"n{n}_s{s}", SimConfig(genome=G(), scenario="star", n_demes=16,
                          deme_size=n, n_found=min(10, n), g_split=3, n_generations=ng,
                          seed=200 + s, trees_at=[10, ng // 4, ng] if (s == 0 and n == 50) else None)))
    if name == "hier":
        for iv in (2, 10, 30, 60):
            for n in (50, 200):
                if n == 200 and iv not in (10, 60):
                    continue
                ng = 3 + 5 * iv + (300 if n == 50 else 1000)
                for s in range(3):
                    last = 3 + 4 * iv
                    J.append((name, f"iv{iv}_n{n}_s{s}", SimConfig(genome=G(), scenario="hierarchical",
                              n_levels=5, split_interval=iv, first_split=3, deme_size=n, n_found=10,
                              n_generations=ng, seed=300 + s,
                              trees_at=[last + 1, last + iv + 50, ng] if (s == 0 and n == 50) else None)))
    if name == "recomb":
        for ml in (0.0, 0.1, 0.5, 1.0, 3.0, "free"):
            g = G(free_recombination=True) if ml == "free" else G(map_length_M=ml)
            for s in range(3):
                J.append((name, f"star_map{ml}_s{s}", SimConfig(genome=g, scenario="star", n_demes=16,
                          deme_size=50, n_found=10, n_generations=460, seed=400 + s)))
                J.append((name, f"hier_map{ml}_s{s}", SimConfig(genome=g, scenario="hierarchical",
                          n_levels=5, split_interval=10, deme_size=50, n_found=10,
                          n_generations=400, seed=500 + s)))
        # one chromosome, no recombination: only 4 possible fixed genotypes exist
        for s in range(3):
            J.append((name, f"star_1chrom_norec_s{s}", SimConfig(
                genome=G(n_chrom=1, markers_per_chrom=2000, map_length_M=0.0), scenario="star",
                n_demes=16, deme_size=50, n_found=10, n_generations=460, seed=600 + s)))
    if name == "density":
        for mpc in (25, 100, 400):
            for s in range(2):
                J.append((name, f"mpc{mpc}_s{s}", SimConfig(genome=G(markers_per_chrom=mpc), scenario="star",
                          n_demes=16, deme_size=50, n_found=10, n_generations=460, seed=700 + s)))
    if name == "alleles":
        for s in range(3):
            J.append((name, f"four_allele_s{s}", SimConfig(genome=G(allele_model="four_allele"),
                      scenario="star", n_demes=16, deme_size=50, n_found=10, n_generations=460,
                      seed=800 + s)))
    if name == "assortative":
        for dm in (0.0, 0.28, 0.25, 0.22, 0.20):
            for s in range(2):
                J.append((name, f"dmax{dm}_s{s}", SimConfig(genome=G(), scenario="panmictic", K=300,
                          n_generations=400, d_max=dm, seed=900 + s)))
    if name == "hetsel":
        for hs in (0.0, 1.0, 3.0):
            for s in range(2):
                # founders' marker heterozygosity is ~0.57; penalise individuals above 0.30
                J.append((name, f"hetsel{hs}_s{s}", SimConfig(genome=G(), scenario="panmictic", K=300,
                          n_generations=400, het_crit=0.30, het_sel=hs, seed=1000 + s)))
    if name == "species":
        for sp, gfun, budget in (("elephant", elephant_like, 180), ("mouse", mouse_like, 6250)):
            cps = sorted(set(default_checkpoints(budget, 45)) | {budget})
            for s in range(3):
                J.append((name, f"{sp}_pan_K1000_s{s}", SimConfig(genome=gfun(), scenario="panmictic",
                          K=1000, n_generations=budget, checkpoints=cps, seed=1100 + s)))
            sizes = (25, 50, 100, 200) if sp == "elephant" else (100, 400, 1000)
            for n in sizes:
                nd = 8 if n >= 1000 else 16
                for s in range(3 if n < 1000 else 2):
                    J.append((name, f"{sp}_star_n{n}_s{s}", SimConfig(genome=gfun(), scenario="star",
                              n_demes=nd, deme_size=n, n_found=10, g_split=3, n_generations=budget,
                              checkpoints=cps, seed=1200 + s)))
            iv, n = (30, 50) if sp == "elephant" else (1000, 200)
            for s in range(3):
                J.append((name, f"{sp}_hier_iv{iv}_n{n}_s{s}", SimConfig(genome=gfun(), scenario="hierarchical",
                          n_levels=5, split_interval=iv, first_split=3, deme_size=n, n_found=10,
                          n_generations=budget, checkpoints=cps, seed=1300 + s,
                          trees_at=[budget] if s == 0 else None)))
    if name == "elephant50":
        cps = sorted(set(default_checkpoints(180, 45)) | {180})
        for n in (50, 100, 140, 200):
            for s in range(3):
                J.append((name, f"elephant_star50_n{n}_s{s}", SimConfig(genome=elephant_like(),
                          scenario="star", n_demes=50, deme_size=n, n_found=10, g_split=3,
                          n_generations=180, checkpoints=cps, seed=1200 + s)))
    if name == "cat":
        NG = 2183
        cps = sorted(set(default_checkpoints(NG, 45)) | {873, 1149, NG})
        for s in range(3):
            J.append((name, f"cat_pan_K1000_s{s}", SimConfig(genome=cat_like(), scenario="panmictic",
                      K=1000, n_generations=NG, checkpoints=cps, seed=1400 + s)))
        for n in (50, 150, 500):
            for s in range(3 if n < 500 else 2):
                J.append((name, f"cat_star37_n{n}_s{s}", SimConfig(genome=cat_like(), scenario="star",
                          n_demes=37, deme_size=n, n_found=10, g_split=3, n_generations=NG,
                          checkpoints=cps, seed=1500 + s)))
                for iv in (10, 50):
                    J.append((name, f"cat_hier32_iv{iv}_n{n}_s{s}", SimConfig(genome=cat_like(),
                              scenario="hierarchical", n_levels=5, split_interval=iv, first_split=3,
                              deme_size=n, n_found=10, n_generations=NG, checkpoints=cps,
                              seed=1600 + s, trees_at=[1149] if (s == 0 and n == 150) else None)))
    if name == "mut_cat":
        NG = 2183
        cps = sorted(set(default_checkpoints(NG, 40)) | {873, 1149, NG})
        mk = dict(mut_rate=MU["cat"], mut_windows=MUT_WINDOWS, checkpoints=cps, n_generations=NG)
        J.append((name, "cat_pan_K1000_s0", SimConfig(genome=cat_like(), scenario="panmictic",
                  K=1000, seed=2400, **mk)))
        for n, reps in ((50, 2), (150, 2), (500, 1)):
            for s in range(reps):
                J.append((name, f"cat_star37_n{n}_s{s}", SimConfig(genome=cat_like(), scenario="star",
                          n_demes=37, deme_size=n, n_found=10, g_split=3, seed=2500 + s, **mk)))
        for iv, n in ((10, 150), (50, 150), (50, 50), (10, 500)):
            J.append((name, f"cat_hier32_iv{iv}_n{n}_s0", SimConfig(genome=cat_like(),
                      scenario="hierarchical", n_levels=5, split_interval=iv, first_split=3,
                      deme_size=n, n_found=10, seed=2600, **mk)))
    if name == "mut_rates":
        NG = 2183
        cps = sorted(set(default_checkpoints(NG, 30)) | {873, 1149, NG})
        for mult, nw in ((10, 300), (100, 60), (1000, 15), (10000, 4)):
            J.append((name, f"cat_star37_n150_x{mult}_s0", SimConfig(genome=cat_like(), scenario="star",
                      n_demes=37, deme_size=150, n_found=10, g_split=3, n_generations=NG,
                      mut_rate=MU["cat"] * mult, mut_windows=nw, checkpoints=cps, seed=2700)))
    if name == "mut_species":
        for sp, gfun, budget in (("elephant", elephant_like, 180), ("mouse", mouse_like, 6250)):
            cps = sorted(set(default_checkpoints(budget, 40)) | {budget})
            mk = dict(mut_rate=MU[sp], mut_windows=MUT_WINDOWS, checkpoints=cps, n_generations=budget)
            J.append((name, f"{sp}_pan_K1000_s0", SimConfig(genome=gfun(), scenario="panmictic",
                      K=1000, seed=2800, **mk)))
            sizes = ((25, 2), (50, 2), (100, 2), (200, 2)) if sp == "elephant" else ((100, 2), (400, 1), (1000, 1))
            for n, reps in sizes:
                nd = 8 if n >= 1000 else 16
                for s in range(reps):
                    J.append((name, f"{sp}_star_n{n}_s{s}", SimConfig(genome=gfun(), scenario="star",
                              n_demes=nd, deme_size=n, n_found=10, g_split=3, seed=2900 + s, **mk)))
            iv, n = (30, 50) if sp == "elephant" else (1000, 200)
            J.append((name, f"{sp}_hier_iv{iv}_n{n}_s0", SimConfig(genome=gfun(), scenario="hierarchical",
                      n_levels=5, split_interval=iv, first_split=3, deme_size=n, n_found=10,
                      seed=3000, **mk)))
    return J


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating,)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, float) and np.isnan(x):
        return None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def do(job):
    exp, tag, cfg = job
    d = os.path.join(OUT, exp)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, tag + ".json")
    if os.path.exists(path):
        return tag, "cached"
    out = run(cfg)
    snaps = out.pop("snapshots")
    if snaps:
        arrs = {}
        for g, sn in snaps.items():
            for k, v in sn.items():
                arrs[f"g{g}{k}"] = np.asarray(v)
        np.savez_compressed(os.path.join(d, tag + "_trees.npz"), **arrs)
    with open(path + ".tmp", "w") as f:
        json.dump(_clean(out), f)
    os.replace(path + ".tmp", path)
    return tag, f"{out['runtime_s']:.0f}s"


if __name__ == "__main__":
    names = sys.argv[1:] or ["panmictic", "star", "hier", "recomb", "density", "alleles",
                             "assortative", "hetsel"]
    jobs = [j for n in names for j in jobs_for(n)]
    # longest first for better packing
    jobs.sort(key=lambda j: -(j[2].n_generations * (j[2].K if j[2].scenario == "panmictic"
                                                    else j[2].deme_size * max(j[2].n_demes, 32))))
    print(len(jobs), "jobs", flush=True)
    with Pool(int(os.environ.get("NPROC", "4"))) as p:
        for tag, msg in p.imap_unordered(do, jobs):
            print(tag, msg, flush=True)
