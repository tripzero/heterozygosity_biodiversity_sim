"""Minimal smoke run: small genome, small population, runs in seconds."""
from recsim.core import GenomeConfig
from recsim.scenarios import SimConfig, run

for sc in ["panmictic", "star", "hierarchical"]:
    cfg = SimConfig(genome=GenomeConfig(n_chrom=5, markers_per_chrom=200), scenario=sc,
                    n_generations=60, K=200, n_demes=8, deme_size=30, n_found=6,
                    n_levels=3, split_interval=8, sample_total=80, verbose=True)
    out = run(cfg)
    print(sc, "runtime %.1fs" % out["runtime_s"], "\n")
