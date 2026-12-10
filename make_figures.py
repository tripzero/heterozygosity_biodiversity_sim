"""
Build figures and a summary table from results/.

    python3 make_figures.py

Generation times used to convert generations to years (see README for sources):
  African savanna elephant  25 years     -> 4,500 years = 180 generations
  wild house mouse          0.72 years   -> 4,500 years = 6,250 generations
  house mouse, best case    0.25 years   -> 4,500 years = 18,000 generations
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

YEARS = 4500
GT = {"elephant (25 yr)": 25.0, "mouse, wild (0.72 yr)": 0.72, "mouse, best case (0.25 yr)": 0.25}
BUDGET = {k: YEARS / v for k, v in GT.items()}
BCOL = {"elephant (25 yr)": "#b5413b", "mouse, wild (0.72 yr)": "#2f6db3",
        "mouse, best case (0.25 yr)": "#7aa6d9"}

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})


def load(exp):
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(RES, exp, "*.json"))):
        tag = os.path.basename(p)[:-5]
        key = tag.rsplit("_s", 1)[0]
        with open(p) as f:
            runs[key].append(json.load(f))
    return runs


def series(runs, field):
    """Stack a field across replicates on the common generation grid."""
    gens = [r["gen"] for r in runs[0]["history"]]
    ys = []
    for r in runs:
        h = {x["gen"]: x for x in r["history"]}
        ys.append([np.nan if h.get(g, {}).get(field) is None else h[g][field] for g in gens])
    return np.array(gens), np.array(ys, dtype=float)


def budget_lines(ax, which=None, label=True, ymax=None):
    for k, b in BUDGET.items():
        if which and k not in which:
            continue
        ax.axvline(b, color=BCOL[k], ls="--", lw=1)
        if label:
            ax.text(b, ax.get_ylim()[1] if ymax is None else ymax, f" 4,500 yr\n {k.split(' (')[0]}",
                    color=BCOL[k], fontsize=7, va="top", ha="left")


def first_gen(gens, y, thr):
    ok = np.nonzero(y >= thr)[0]
    return gens[ok[0]] if len(ok) else np.nan


summary = {}

# ---------------------------------------------------------------------------
# Figure 1: heterozygosity decay
# ---------------------------------------------------------------------------
pan = load("panmictic")
star = load("star")
hier = load("hier")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for key, col in (("K100", "#555"), ("K1000", "#000")):
    if key in pan:
        g, y = series(pan[key], "H_obs")
        ax[0].plot(np.maximum(g, 0.8), np.nanmean(y, 0), color=col, lw=2,
                   label=f"one population, N = {key[1:]}")
        gg = np.geomspace(1, 2e4, 200)
        N = int(key[1:])
        ax[0].plot(gg, np.exp(-gg / (2 * N)) * 0.62, color=col, lw=0.8, ls=":")
cmap = plt.get_cmap("viridis")
sizes = sorted({int(k[1:]) for k in star})
for i, n in enumerate(sizes):
    g, y = series(star[f"n{n}"], "H_obs_within")
    ax[0].plot(np.maximum(g, 0.8), np.nanmean(y, 0), color=cmap(i / max(1, len(sizes) - 1)), lw=1.3,
               label=f"16 isolated demes of {n}")
# analytic large populations
for N, ls in ((1e4, "-."), (1e5, (0, (1, 3)))):
    gg = np.geomspace(1, 2e4, 200)
    ax[0].plot(gg, 0.62 * np.exp(-gg / (2 * N)), color="#999", lw=1, ls=ls, label=f"theory, N = {int(N):,}")
ax[0].set_xscale("log"); ax[0].set_ylim(0, 1.1); ax[0].set_xlim(0.8, 2e4)
ax[0].set_xlabel("generations since the founding pair"); ax[0].set_ylabel("heterozygosity / founders' value")
ax[0].set_title("A. Heterozygosity left in individuals")
budget_lines(ax[0], ymax=1.1)
ax[0].legend(fontsize=7, loc="lower left")

# first generations: bottleneck
for key, col in (("K100", "#555"), ("K1000", "#000")):
    if key in pan:
        g, y = series(pan[key], "H_obs")
        m = g <= 12
        ax[1].plot(g[m], np.nanmean(y, 0)[m], "o-", color=col, label=f"N grows 2,4,8.. to {key[1:]}")
        g2, y2 = series(pan[key], "poly_total")
        ax[1].plot(g2[m], np.nanmean(y2, 0)[m], "s--", color=col, alpha=0.6,
                   label=f"fraction of founder variants still present (N={key[1:]})")
ax[1].set_xlabel("generation"); ax[1].set_ylim(0, 1.1)
ax[1].set_title("B. The founding bottleneck (first 12 generations)")
ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_heterozygosity.png")); plt.close(fig)

if "K1000" in pan:
    g, y = series(pan["K1000"], "H_obs")
    m = np.nanmean(y, 0)
    summary["panmictic_K1000_H_at"] = {int(x): float(v) for x, v in zip(g, m) if x in (1, 2, 3, 5, 10, 180, 1000, 6250) or x == g[-1]}
    g, y = series(pan["K1000"], "n_species_sample")
    summary["panmictic_K1000_max_species"] = float(np.nanmax(y))

# ---------------------------------------------------------------------------
# Figure 2: number of operational species vs time; Figure 3: time to species vs deme size
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
t50 = {}; t100 = {}
for i, n in enumerate(sizes):
    g, y = series(star[f"n{n}"], "n_species_demes")
    c = cmap(i / max(1, len(sizes) - 1))
    ax[0].plot(np.maximum(g, 0.8), np.nanmean(y, 0), color=c, lw=1.5, label=f"demes of {n}")
    g, fp = series(star[f"n{n}"], "frac_pairs_isolated")
    t50[n] = [first_gen(g, row, 0.5) for row in fp]
    t100[n] = [first_gen(g, row, 0.999) for row in fp]
for key, col in (("K1000", "#000"),):
    if key in pan:
        g, y = series(pan[key], "n_species_sample")
        ax[0].plot(np.maximum(g, 0.8), np.nanmean(y, 0), color=col, lw=2, label="one population, N = 1000")
ax[0].set_xscale("log"); ax[0].set_ylim(0, 17); ax[0].set_xlim(0.8, 2e4)
ax[0].set_xlabel("generations since the founding pair"); ax[0].set_ylabel("operational species (max 16)")
ax[0].set_title("A. Diagnosable groups among 16 isolated demes")
budget_lines(ax[0], ymax=17)
ax[0].legend(fontsize=7, loc="center left")

ns = np.array(sizes, float)
m50 = np.array([np.nanmean(t50[n]) for n in sizes]); m100 = np.array([np.nanmean(t100[n]) for n in sizes])
ax[1].plot(ns, m50, "o-", color="#333", label="half of deme pairs diagnosably distinct")
ax[1].plot(ns, m100, "s-", color="#999", label="all deme pairs distinct")
ok = np.isfinite(m50)
slope50 = float(np.sum(ns[ok] * m50[ok]) / np.sum(ns[ok] ** 2))
ok2 = np.isfinite(m100)
slope100 = float(np.sum(ns[ok2] * m100[ok2]) / np.sum(ns[ok2] ** 2)) if ok2.any() else np.nan
xx = np.geomspace(10, 1e5, 100)
ax[1].plot(xx, slope50 * xx, color="#333", lw=0.8, ls=":")
ax[1].plot(xx, slope100 * xx, color="#999", lw=0.8, ls=":")
for k, b in BUDGET.items():
    ax[1].axhline(b, color=BCOL[k], ls="--", lw=1)
    ax[1].text(12, b * 1.08, f"4,500 yr, {k}: max deme ~{b / slope50:,.0f}", color=BCOL[k], fontsize=7)
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlim(10, 1e5)
ax[1].set_xlabel("deme size (individuals, constant)"); ax[1].set_ylabel("generations needed")
ax[1].set_title("B. Time for isolated demes to become diagnosable")
ax[1].legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_species.png")); plt.close(fig)
summary["star_t50_gens"] = {int(n): float(np.nanmean(t50[n])) for n in sizes}
summary["star_tall_gens"] = {int(n): float(np.nanmean(t100[n])) for n in sizes}
summary["star_t50_slope_gens_per_individual"] = slope50
summary["star_tall_slope_gens_per_individual"] = slope100
summary["max_deme_size_for_species_in_4500yr"] = {k: b / slope50 for k, b in BUDGET.items()}

# ---------------------------------------------------------------------------
# Figure 3: dendrograms early / middle / late
# ---------------------------------------------------------------------------
def tree_panel(ax, D, labels, title, color_by=None):
    Z = linkage(squareform(D, checks=False), method="average")
    dn = dendrogram(Z, ax=ax, no_labels=True, color_threshold=0, above_threshold_color="#444",
                    link_color_func=lambda k: "#444")
    if color_by is not None:
        leaves = dn["leaves"]
        uniq = sorted(set(color_by))
        cm = plt.get_cmap("tab20")
        cols = [cm(uniq.index(color_by[i]) % 20) for i in leaves]
        ax.scatter(np.arange(len(leaves)) * 10 + 5, np.zeros(len(leaves)), c=cols, s=6, zorder=3,
                   clip_on=False)
    ax.set_title(title, fontsize=8); ax.set_ylabel("distance", fontsize=7)
    ax.grid(False)


tree_sets = []
p = glob.glob(os.path.join(RES, "panmictic", "K1000_s0_trees.npz"))
if p: tree_sets.append(("One population (N=1000)", np.load(p[0]), False))
p = glob.glob(os.path.join(RES, "star", "n50_s0_trees.npz"))
if p: tree_sets.append(("16 isolated demes of 50 (star)", np.load(p[0]), False))
p = glob.glob(os.path.join(RES, "hier", "iv30_n50_s0_trees.npz"))
if p: tree_sets.append(("32 demes, nested splits every 30 gens", np.load(p[0]), True))
if tree_sets:
    fig, axes = plt.subplots(len(tree_sets), 3, figsize=(12, 3.0 * len(tree_sets)))
    axes = np.atleast_2d(axes)
    for r, (name, z, deme_level) in enumerate(tree_sets):
        gens = sorted({int(k[1:].split("_")[0]) for k in z.files})
        for c, g in enumerate(gens[:3]):
            D = z[f"g{g}_D"]
            names = list(z[f"g{g}_sample_names"]) if f"g{g}_sample_names" in z.files else None
            tree_panel(axes[r, c], D, None,
                       f"{name}\ngeneration {g} (elephant {g * 25:,} yr / mouse {g * 0.72:,.0f} yr)",
                       color_by=names)
    fig.suptitle("UPGMA trees of sampled individuals (dots = deme of origin)", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_trees.png")); plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 4: is the pattern nested?  hierarchical vs star
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
ivs = sorted({int(k.split("_")[0][2:]) for k in hier if k.endswith("_n50")})
hcol = plt.get_cmap("plasma")
hsum = {}
for i, iv in enumerate(ivs):
    key = f"iv{iv}_n50"
    c = hcol(i / max(1, len(ivs)))
    last = 3 + 4 * iv
    g, y = series(hier[key], "deme_true_tree_corr")
    ax[0, 0].plot(g, np.nanmean(y, 0), color=c, label=f"split every {iv} gens")
    g, y = series(hier[key], "deme_clade_recovery")
    ax[0, 1].plot(g, np.nanmean(y, 0), color=c, label=f"split every {iv} gens")
    g, ri = series(hier[key], "deme_RI"); _, rin = series(hier[key], "deme_RI_null")
    ax[1, 0].plot(g, np.nanmean(ri, 0), color=c, label=f"split every {iv} gens")
    ax[1, 0].plot(g, np.nanmean(rin, 0), color=c, ls=":", lw=0.8)
    g, rs = series(hier[key], "deme_resolution")
    ax[1, 1].plot(g, np.nanmean(rs, 0), color=c, label=f"split every {iv} gens")
    gl, yl = series(hier[key], "n_species_demes")
    hsum[iv] = dict(
        true_tree_corr_end=float(np.nanmean(series(hier[key], "deme_true_tree_corr")[1][:, -1])),
        clade_recovery_end=float(np.nanmean(series(hier[key], "deme_clade_recovery")[1][:, -1])),
        RI_end=float(np.nanmean(ri[:, -1])), RI_null_end=float(np.nanmean(rin[:, -1])),
        CI_end=float(np.nanmean(series(hier[key], "deme_CI")[1][:, -1])),
        CI_null_end=float(np.nanmean(series(hier[key], "deme_CI_null")[1][:, -1])),
        resolution_end=float(np.nanmean(rs[:, -1])),
        delta_end=float(np.nanmean(series(hier[key], "deme_delta")[1][:, -1])),
        species_end=float(np.nanmean(yl[:, -1])),
        H_within_at_last_split=float(np.nanmean(series(hier[key], "H_obs_within")[1][:, np.searchsorted(gl, last)])),
        gens=int(gl[-1]))
if "n50" in star:
    g, ri = series(star["n50"], "deme_RI"); _, rin = series(star["n50"], "deme_RI_null")
    ax[1, 0].plot(g, np.nanmean(ri, 0), color="#2a9d8f", lw=2, label="star, 16 demes of 50")
    ax[1, 0].plot(g, np.nanmean(rin, 0), color="#2a9d8f", ls=":", lw=0.8)
    g, rs = series(star["n50"], "deme_resolution")
    ax[1, 1].plot(g, np.nanmean(rs, 0), color="#2a9d8f", lw=2, label="star, 16 demes of 50")
    hsum["star_n50"] = dict(RI_end=float(np.nanmean(ri[:, -1])), RI_null_end=float(np.nanmean(rin[:, -1])),
                            resolution_end=float(np.nanmean(rs[:, -1])),
                            delta_end=float(np.nanmean(series(star["n50"], "deme_delta")[1][:, -1])),
                            CI_end=float(np.nanmean(series(star["n50"], "deme_CI")[1][:, -1])),
                            CI_null_end=float(np.nanmean(series(star["n50"], "deme_CI_null")[1][:, -1])))
ax[0, 0].set_title("A. Correlation of deme distances with true split history")
ax[0, 1].set_title("B. Fraction of true clades recovered by UPGMA")
ax[1, 0].set_title("C. Retention index of deme consensus genomes (dotted = shuffled null)")
ax[1, 1].set_title("D. Quartet resolution (0 = star, higher = nested)")
for a in ax.flat:
    a.set_xlabel("generation"); a.legend(fontsize=7)
    a.axvline(BUDGET["elephant (25 yr)"], color=BCOL["elephant (25 yr)"], ls="--", lw=1)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_nesting.png")); plt.close(fig)
summary["hierarchical_n50"] = hsum

# ---------------------------------------------------------------------------
# Figure 5: sensitivity (recombination, marker density, founder heterozygosity)
# ---------------------------------------------------------------------------
rec = load("recomb")
dens = load("density")
alle = load("alleles")
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
maps = ["0.0", "0.1", "0.5", "1.0", "3.0", "free"]
rsum = {}
for i, ml in enumerate(maps):
    key = f"star_map{ml}"
    if key not in rec:
        continue
    g, fp = series(rec[key], "frac_pairs_isolated")
    gs, sp = series(rec[key], "n_species_demes")
    _, rs = series(rec[f"hier_map{ml}"], "deme_true_tree_corr")
    _, cl = series(rec[f"hier_map{ml}"], "deme_clade_recovery")
    _, hd = series(rec[key], "deme_delta")
    _, ri = series(rec[f"hier_map{ml}"], "deme_RI")
    _, rin = series(rec[f"hier_map{ml}"], "deme_RI_null")
    _, Hv = series(rec[key], "H_obs_within")
    rsum[ml] = dict(t50=float(np.nanmean([first_gen(g, r, 0.5) for r in fp])),
                    species_end=float(np.nanmean(sp[:, -1])),
                    H_within_gen100=float(np.nanmean(Hv[:, np.searchsorted(g, 100)])),
                    star_delta_end=float(np.nanmean(hd[:, -1])),
                    hier_true_corr_end=float(np.nanmean(rs[:, -1])),
                    hier_clade_recovery_end=float(np.nanmean(cl[:, -1])),
                    hier_RI_end=float(np.nanmean(ri[:, -1])), hier_RI_null_end=float(np.nanmean(rin[:, -1])))
    ax[0].plot(g, np.nanmean(fp, 0), color=plt.get_cmap("cividis")(i / 5), label=f"map {ml} M/chrom")
if "star_1chrom_norec" in rec:
    g, fp = series(rec["star_1chrom_norec"], "frac_pairs_isolated")
    gs, sp = series(rec["star_1chrom_norec"], "n_species_demes")
    ax[0].plot(g, np.nanmean(fp, 0), color="crimson", lw=2, label="1 chromosome, no crossing-over")
    rsum["1chrom_norec"] = dict(species_end=float(np.nanmean(sp[:, -1])),
                                species_end_each=[float(v) for v in sp[:, -1]],
                                t50=float(np.nanmean([first_gen(g, r, 0.5) for r in fp])))
ax[0].set_xlabel("generation"); ax[0].set_ylabel("fraction of deme pairs diagnosably distinct")
ax[0].set_title("A. Recombination rate (16 demes of 50)")
ax[0].axvline(BUDGET["elephant (25 yr)"], color=BCOL["elephant (25 yr)"], ls="--", lw=1)
ax[0].legend(fontsize=7)
summary["recombination"] = rsum

dsum = {}
for key in sorted(dens, key=lambda k: int(k[3:])):
    g, fp = series(dens[key], "frac_pairs_isolated")
    ax[1].plot(g, np.nanmean(fp, 0), label=f"{20 * int(key[3:]):,} simulated sites")
    dsum[key] = float(np.nanmean([first_gen(g, r, 0.5) for r in fp]))
if "four_allele" in alle:
    g, fp = series(alle["four_allele"], "frac_pairs_isolated")
    ax[1].plot(g, np.nanmean(fp, 0), color="k", ls="--", label="4 distinct alleles per site")
    dsum["four_allele"] = float(np.nanmean([first_gen(g, r, 0.5) for r in fp]))
ax[1].set_xlabel("generation"); ax[1].set_title("B. Site density and allele model (16 demes of 50)")
ax[1].legend(fontsize=7)
summary["density_t50"] = dsum

# founder heterozygosity: absolute fixed differences between demes, by founder het level
hs = [1e-4, 1e-3, 1e-2, 1e-1]
genome = 2.7e9
pv = 0.5 / (1 - 2 / 16)
if "n50" in star:
    g, fd = series(star["n50"], "fixed_diff_mean")
    m = np.nanmean(fd, 0)
    hsum2 = {}
    for h in hs:
        absfd = m * h * genome / pv
        ax[2].plot(np.maximum(g, 0.8), absfd, label=f"founder heterozygosity {h:g} ({h * genome:,.0f} het sites)")
        hsum2[str(h)] = float(absfd[-1])
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_ylim(10, 1e9)
    ax[2].set_xlabel("generation"); ax[2].set_ylabel("mean fixed differences between two demes (sites)")
    ax[2].set_title("C. Founder heterozygosity only rescales divergence\n(16 demes of 50; 2.7 Gb genome)")
    ax[2].axvline(BUDGET["elephant (25 yr)"], color=BCOL["elephant (25 yr)"], ls="--", lw=1)
    ax[2].legend(fontsize=6)
    summary["abs_fixed_diff_end_star_n50_by_founder_het"] = hsum2
    summary["star_n50_fixed_diff_fraction_end"] = float(m[-1])
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_sensitivity.png")); plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 6: optional selection: assortative mating and heterozygosity penalty
# ---------------------------------------------------------------------------
asr = load("assortative"); hsl = load("hetsel")
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
asum = {}
for key in sorted(asr, key=lambda k: -float(k[4:]) if float(k[4:]) > 0 else -9):
    g, y = series(asr[key], "n_species_sample"); _, N = series(asr[key], "N"); _, H = series(asr[key], "H_obs")
    lab = "random mating" if float(key[4:]) == 0 else f"mates only if distance <= {key[4:]}"
    ax[0].plot(np.maximum(g, 0.8), np.nanmean(y, 0), label=lab)
    ax[1].plot(np.maximum(g, 0.8), np.nanmean(N, 0), label=lab)
    _, cl = series(asr[key], "n_clusters")
    asum[key] = dict(max_species=float(np.nanmax(y)), species_end=float(np.nanmean(y[:, -1])),
                     N_end=float(np.nanmean(N[:, -1])), H_end=float(np.nanmean(H[:, -1])),
                     clusters_end=float(np.nanmean(cl[:, -1])))
ax[0].set_xscale("log"); ax[0].set_title("A. Species in one population with distance-limited mating")
ax[0].set_xlabel("generation"); ax[0].legend(fontsize=7)
ax[1].set_xscale("log"); ax[1].set_title("B. Population size"); ax[1].set_xlabel("generation")
hss = {}
for key in sorted(hsl):
    g, H = series(hsl[key], "H_obs"); _, N = series(hsl[key], "N")
    ax[2].plot(np.maximum(g, 0.8), np.nanmean(H, 0), label=f"viability penalty strength {key[6:]}")
    hss[key] = dict(H_gen10=float(np.nanmean(H[:, np.searchsorted(g, 10)])),
                    H_end=float(np.nanmean(H[:, -1])), N_min=float(np.nanmin(N)))
ax[2].set_xscale("log"); ax[2].set_xlabel("generation"); ax[2].set_ylabel("heterozygosity / founders'")
ax[2].set_title("C. Penalty on very high individual heterozygosity")
ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_optional_selection.png")); plt.close(fig)
summary["assortative"] = asum
summary["het_selection"] = hss

# ---------------------------------------------------------------------------
# Figure 7: mouse-like vs elephant-like genomes over 4,500 years
# ---------------------------------------------------------------------------
spr = load("species")
if spr:
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
    ssum = {}
    for r, (sp, gt) in enumerate((("elephant", 25.0), ("mouse", 0.72))):
        keys = [k for k in spr if k.startswith(sp + "_")]
        if not keys:
            continue
        ssum[sp] = {}
        stars = sorted([k for k in keys if "_star_" in k], key=lambda k: int(k.split("_n")[-1]))
        for i, key in enumerate([f"{sp}_pan_K1000"] + stars):
            if key not in spr:
                continue
            g, H = series(spr[key], "H_obs_within"); _, S = series(spr[key], "n_species_demes")
            _, fp = series(spr[key], "frac_pairs_isolated")
            if "_pan_" in key:
                _, S = series(spr[key], "n_species_sample")
                lab, col = "one population, N = 1000", "k"
            else:
                n = int(key.split("_n")[-1]); nd = spr[key][0]["config"]["n_demes"]
                lab, col = f"{nd} isolated demes of {n}", cmap(i / (len(stars) + 1))
            yrs = np.maximum(g, 0.5) * gt
            ax[r, 0].plot(yrs, np.nanmean(H, 0), color=col, label=lab)
            ax[r, 1].plot(yrs, np.nanmean(S, 0), color=col, label=lab)
            ssum[sp][key] = dict(H_end=float(np.nanmean(H[:, -1])), species_end=float(np.nanmean(S[:, -1])),
                                 max_possible=(spr[key][0]["config"]["n_demes"] if "_star_" in key else 1),
                                 frac_pairs_isolated_end=float(np.nanmean(fp[:, -1])),
                                 years_to_half_pairs=float(np.nanmean([first_gen(g, x, 0.5) for x in fp]) * gt)
                                 if "_star_" in key else None)
        hk = [k for k in keys if "_hier_" in k]
        for key in hk:
            g, c = series(spr[key], "deme_true_tree_corr"); _, cl = series(spr[key], "deme_clade_recovery")
            _, ri = series(spr[key], "deme_RI"); _, rin = series(spr[key], "deme_RI_null")
            _, S = series(spr[key], "n_species_demes"); _, H = series(spr[key], "H_obs_within")
            yrs = np.maximum(g, 0.5) * gt
            ax[r, 2].plot(yrs, np.nanmean(c, 0), color="#6a3d9a", label="correlation with true split tree")
            ax[r, 2].plot(yrs, np.nanmean(cl, 0), color="#e66101", label="true clades recovered")
            ax[r, 2].plot(yrs, np.nanmean(ri, 0), color="#1b9e77", label="retention index")
            ax[r, 2].plot(yrs, np.nanmean(rin, 0), color="#1b9e77", ls=":", label="retention index, shuffled null")
            ax[r, 2].plot(yrs, np.nanmean(S, 0) / 32, color="#555", ls="--", label="species / 32 demes")
            cfg = spr[key][0]["config"]
            ssum[sp][key] = dict(true_tree_corr_end=float(np.nanmean(c[:, -1])),
                                 clade_recovery_end=float(np.nanmean(cl[:, -1])),
                                 RI_end=float(np.nanmean(ri[:, -1])), RI_null_end=float(np.nanmean(rin[:, -1])),
                                 species_end=float(np.nanmean(S[:, -1])), H_end=float(np.nanmean(H[:, -1])),
                                 split_every_years=cfg["split_interval"] * gt, deme_size=cfg["deme_size"])
        for c_ in range(3):
            ax[r, c_].set_xscale("log"); ax[r, c_].set_xlabel("years since the founding pair")
            ax[r, c_].axvline(4500, color="crimson", ls="--", lw=1)
            ax[r, c_].legend(fontsize=6)
        ax[r, 0].set_ylabel("heterozygosity / founders' (within demes)")
        ax[r, 0].set_title(f"{sp}-like genome ({gt:g} yr/generation): heterozygosity")
        ax[r, 1].set_ylabel("operational species")
        ax[r, 1].set_title(f"{sp}: diagnosable groups")
        ax[r, 2].set_title(f"{sp}: nesting, 32 demes from 5 rounds of splits")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig7_mouse_vs_elephant.png")); plt.close(fig)
    summary["species_runs"] = ssum

# ---------------------------------------------------------------------------
# Figure 8: Jeanson-style cat kind (2% founder heterozygosity, 4,365 years)
# ---------------------------------------------------------------------------
cat = load("cat")
if cat:
    H_F = 0.02
    CAT_GT = {"2 yr (Frello)": 2.0, "3.8 yr (domestic cat)": 3.8, "5 yr (lion, tiger)": 5.0}
    CAT_YEARS = 4365
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    csum = {}
    gt = 3.8
    def at(g, y, gen):
        i = int(np.searchsorted(g, gen)); i = min(i, len(g) - 1)
        return float(np.nanmean(y[:, i]))
    keys = sorted(cat, key=lambda k: (("pan" not in k), k))
    cols = {"50": "#1b9e77", "150": "#7570b3", "500": "#d95f02"}
    for key in keys:
        cfgk = cat[key][0]["config"]
        g, H = series(cat[key], "H_obs_within")
        _, dist = series(cat[key], "deme_mean_dist") if "_pan_" not in key else (None, None)
        sp_field = "n_species_sample" if "_pan_" in key else "n_species_demes"
        _, S = series(cat[key], sp_field)
        yrs = np.maximum(g, 0.5) * gt
        pv = cfgk["genome"]["real_variable_sites"] / cfgk["genome"]["genome_size_bp"]
        if "_pan_" in key:
            col, ls, lab = "k", "-", "one population, N = 1000"
        else:
            n = key.split("_n")[-1]; col = cols.get(n, "grey")
            ls = "-" if "star" in key else ("--" if "iv10" in key else ":")
            lab = ("37 lineages, all split at once" if "star" in key else
                   f"32 lineages, nested splits every {cfgk['split_interval']} gens") + f", {n} each"
        ax[0, 0].plot(yrs, np.nanmean(H, 0) * H_F * 100, color=col, ls=ls, label=lab)
        ax[0, 1].plot(yrs, np.nanmean(S, 0), color=col, ls=ls, label=lab)
        if dist is not None:
            ax[1, 0].plot(yrs, np.nanmean(dist, 0) * pv * 100, color=col, ls=ls, label=lab)
        rec_ = {}
        for gname, gtv in CAT_GT.items():
            gen = int(CAT_YEARS / gtv + 0.5)
            r_ = dict(gens=gen, het_pct=at(g, H, gen) * H_F * 100, fold_drop=1.0 / max(at(g, H, gen), 1e-9),
                      species=at(g, S, gen))
            if dist is not None:
                r_["mean_divergence_pct"] = at(g, dist, gen) * pv * 100
            if "hier" in key:
                for f_ in ("deme_RI", "deme_RI_null", "deme_clade_recovery", "deme_true_tree_corr"):
                    _, y_ = series(cat[key], f_); r_[f_] = at(g, y_, gen)
            rec_[gname] = r_
        csum[key] = rec_
        if "hier" in key:
            _, ri = series(cat[key], "deme_RI"); _, rin = series(cat[key], "deme_RI_null")
            ax[1, 1].plot(yrs, np.nanmean(ri, 0), color=col, ls=ls, label=lab)
            ax[1, 1].plot(yrs, np.nanmean(rin, 0), color=col, ls=ls, lw=0.6, alpha=0.6)
    for lo, hi, nm, c_ in ((0.049, 0.073, "tiger today", "#e7298a"), (0.048, 0.058, "lion today", "#66a61e")):
        ax[0, 0].axhspan(lo, hi, color=c_, alpha=0.25)
        ax[0, 0].text(2.5, hi * 1.15, nm, color=c_, fontsize=7)
    ax[0, 0].axhspan(0.006, 0.322, color="#999", alpha=0.08)
    ax[0, 0].text(2.5, 0.25, "range across felid species today", color="#666", fontsize=7)
    ax[0, 0].set_yscale("log"); ax[0, 0].set_ylim(1e-3, 3)
    ax[0, 0].set_ylabel("heterozygosity within a lineage (% of sites)")
    ax[0, 0].set_title("A. Heterozygosity: from 2% in the founders")
    ax[0, 1].set_ylabel("diagnosable species"); ax[0, 1].set_title("B. Diagnosable species (max 37 or 32)")
    ax[1, 0].axhline(2.0, color="crimson", lw=1); ax[1, 0].text(20, 1.93, "founders' heterozygosity, 2%", color="crimson", fontsize=7)
    ax[1, 0].set_ylabel("mean divergence between lineages (% of sites)")
    ax[1, 0].set_title("C. Divergence between lineages")
    ax[1, 1].set_ylabel("retention index (thin = shuffled null)"); ax[1, 1].set_title("D. Nesting of the 32 nested-split lineages")
    for a in ax.flat:
        a.set_xscale("log"); a.set_xlabel("years since the founding pair (3.8 yr per generation)")
        a.axvline(CAT_YEARS, color="crimson", ls="--", lw=1)
    ax[0, 1].legend(fontsize=6, loc="upper left")
    fig.suptitle("Cat kind after Jeanson & Lisle 2016: one pair, 2% heterozygosity, cat genome and map", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig8_cat_kind.png")); plt.close(fig)
    # Ne needed for the observed fold-drops under drift alone: H_t/H_0 = exp(-t/(2 Ne))
    need = {}
    for gname, gtv in CAT_GT.items():
        t = CAT_YEARS / gtv
        need[gname] = {f"{lo:g}-{hi:g}%": [t / (2 * np.log(H_F * 100 / hi)), t / (2 * np.log(H_F * 100 / lo))]
                       for lo, hi in ((0.049, 0.073), (0.048, 0.058))}
    summary["cat_kind"] = csum
    summary["cat_kind_Ne_needed_for_modern_het"] = need

# ---------------------------------------------------------------------------
# Figure 9: with new mutations (results/mut_*)
# ---------------------------------------------------------------------------
MU = {"cat": 0.86e-8, "mouse": 5.4e-9, "elephant": 1.26e-8}
GTY = {"cat": 3.8, "mouse": 0.72, "elephant": 25.0}
mc, ms, mr = load("mut_cat"), load("mut_species"), load("mut_rates")
if mc or ms or mr:
    def sp_of(key):
        return key.split("_")[0]

    def at_gen(runs, field, gen):
        g, y = series(runs, field)
        i = min(int(np.searchsorted(g, gen)), len(g) - 1)
        return float(np.nanmean(y[:, i])), int(g[i])

    msum = {}
    for exp, R in (("mut_cat", mc), ("mut_species", ms), ("mut_rates", mr)):
        for key, runs in R.items():
            sp = sp_of(key)
            cfg0 = runs[0]["config"]; G_ = cfg0["genome"]
            pv = G_["real_variable_sites"] / G_["genome_size_bp"]
            fh = G_["founder_het"]
            gens = {"cat": [873, 1149, 2183]}.get(sp, [cfg0["n_generations"]])
            if exp == "mut_rates":
                gens = [1149]
            out = {}
            for gen in gens:
                r_ = {}
                for f_ in ("genes_alleles_kind", "genes_alleles_kind_founder_only", "genes_alleles_kind_max",
                           "genes_alleles_kind_p99", "genes_alleles_lineage", "genes_alleles_lineage_founder_only",
                           "mut_fixed_per_site", "mut_fixed_genome", "mut_het_site_within", "mut_div_between",
                           "mut_fixed_diff_between", "H_obs_within", "deme_mean_dist", "n_species_demes",
                           "n_species_sample", "genes_copies_sampled", "mut_seg_per_deme"):
                    try:
                        r_[f_], gg = at_gen(runs, f_, gen)
                    except Exception:
                        pass
                r_["gen"] = gg
                r_["years_at_%gyr" % GTY[sp]] = gg * GTY[sp]
                r_["founder_het_left_pct"] = r_.get("H_obs_within", np.nan) * fh * 100
                r_["new_mut_het_pct"] = r_.get("mut_het_site_within", np.nan) * 100
                r_["founder_divergence_pct"] = r_.get("deme_mean_dist", np.nan) * pv * 100
                r_["new_mut_divergence_pct"] = r_.get("mut_div_between", np.nan) * 100
                r_["substitutions_per_site_per_generation"] = r_.get("mut_fixed_per_site", np.nan) / max(gg, 1)
                r_["substitutions_per_site_per_year"] = r_["substitutions_per_site_per_generation"] / GTY[sp]
                r_["mutation_rate"] = cfg0["mut_rate"]
                out[str(gen)] = r_
            msum[f"{exp}/{key}"] = out
    summary["mutation"] = msum

    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    gt = GTY["cat"]
    cols = {"50": "#1b9e77", "150": "#7570b3", "500": "#d95f02", "1000": "k"}
    for key, runs in sorted(mc.items()):
        n = key.split("_n")[-1] if "_n" in key else "1000"
        if "_pan_" in key:
            n, lab = "1000", "one population of 1,000"
        elif "star" in key:
            lab = f"37 lineages of {n}"
        else:
            lab = f"32 nested lineages of {n}, splits every {runs[0]['config']['split_interval']} gens"
        ls = "-" if ("star" in key or "_pan_" in key) else ("--" if "iv10" in key else ":")
        g, A = series(runs, "genes_alleles_kind"); _, F = series(runs, "genes_alleles_kind_founder_only")
        _, Al = series(runs, "genes_alleles_lineage")
        yrs = np.maximum(g, 0.5) * gt
        ax[0, 0].plot(yrs, np.nanmean(A, 0), color=cols[n], ls=ls, label=lab)
        ax[0, 0].plot(yrs, np.nanmean(F, 0), color=cols[n], ls=ls, lw=0.6, alpha=0.6)
        ax[0, 1].plot(yrs, np.nanmean(Al, 0), color=cols[n], ls=ls, label=lab)
    rc = plt.get_cmap("magma")
    for i, (key, runs) in enumerate(sorted(mr.items(), key=lambda kv: kv[1][0]["config"]["mut_rate"])):
        mult = runs[0]["config"]["mut_rate"] / MU["cat"]
        g, A = series(runs, "genes_alleles_kind"); _, Al = series(runs, "genes_alleles_lineage")
        yrs = np.maximum(g, 0.5) * gt
        lab = f"37 lineages of 150, {mult:,.0f}x the cat mutation rate"
        ax[0, 0].plot(yrs, np.nanmean(A, 0), color=rc(0.2 + 0.18 * i), lw=1.6, label=lab)
        ax[0, 1].plot(yrs, np.nanmean(Al, 0), color=rc(0.2 + 0.18 * i), lw=1.6, label=lab)
    for a in (ax[0, 0], ax[0, 1]):
        a.axhline(4, color="grey", lw=0.8); a.text(1, 4.4, "founders: at most 4", fontsize=7, color="grey")
        a.axhline(11328, color="crimson", lw=0.8); a.text(0.99, 12500, "HLA-B in humans today: 11,328", fontsize=7, color="crimson", ha="right", transform=a.get_yaxis_transform())
        a.axhline(50, color="#555", lw=0.8, ls="--"); a.text(1, 56, "typical human gene: ~50 haplotypes in 57 genomes", fontsize=7, color="#555")
        a.set_yscale("log"); a.set_xscale("log"); a.set_ylim(0.8, 3e4)
        a.set_xlabel("years since the founding pair (3.8 yr per generation)")
        a.axvline(4365, color="crimson", ls="--", lw=1)
    ax[0, 0].set_ylabel("versions of a 10 kb gene (mean over genes)")
    ax[0, 0].set_title("A. Versions per gene across the whole cat kind\n(thin = founder copies only, no mutation)")
    ax[0, 1].set_title("B. Versions per gene within one lineage (species)")
    ax[0, 0].legend(fontsize=6, loc="upper left", bbox_to_anchor=(0, 0.93))
    # C: substitutions accumulated per lineage vs expectation u*t
    for sp, R in (("cat", mc), ("mouse", ms), ("elephant", ms)):
        keys = [k for k in R if k.startswith(sp + "_") and "_star" in k]
        for j, key in enumerate(sorted(keys)):
            g, y = series(R[key], "mut_fixed_per_site")
            ax[1, 0].plot(np.maximum(g, 1), np.nanmean(y, 0), color={"cat": "#7570b3", "mouse": "#2f6db3", "elephant": "#b5413b"}[sp],
                          alpha=0.4 + 0.15 * j, lw=1, label=f"{sp}, {key.split('_')[-1]}" if True else None)
        gg = np.geomspace(1, 7000, 50)
        ax[1, 0].plot(gg, MU[sp] * gg, color="k", lw=0.7, ls=":")
    ax[1, 0].set_xscale("log"); ax[1, 0].set_yscale("log"); ax[1, 0].set_ylim(1e-9, 1e-4)
    ax[1, 0].set_xlabel("generations"); ax[1, 0].set_ylabel("new mutations fixed per site, per lineage")
    ax[1, 0].set_title("C. Substitutions per lineage (dotted: mutation rate x generations)")
    ax[1, 0].legend(fontsize=5.5, ncol=2)
    # D: divergence between lineages at 4,365 years (cat, 3.8 yr): founder part vs new-mutation part
    names, fpart, mpart = [], [], []
    for key in sorted(mc):
        if "_pan_" in key:
            continue
        r_ = msum[f"mut_cat/{key}"]["1149"]
        names.append(key.replace("cat_", "").replace("_s", ""))
        fpart.append(r_["founder_divergence_pct"]); mpart.append(r_["new_mut_divergence_pct"])
    x = np.arange(len(names))
    ax[1, 1].bar(x, fpart, color="#999", label="sorted founder variation")
    ax[1, 1].bar(x, mpart, bottom=fpart, color="crimson", label="new mutations")
    ax[1, 1].axhline(2.0, color="k", lw=0.8); ax[1, 1].text(-0.4, 2.03, "founders' 2%", fontsize=7)
    ax[1, 1].set_xticks(x); ax[1, 1].set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ax[1, 1].set_ylabel("mean divergence between lineages (% of sites)")
    ax[1, 1].set_title("D. Cat lineages after 4,365 years at 3.8 yr/generation")
    ax[1, 1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig9_mutation.png")); plt.close(fig)

summary["generation_budget_4500yr"] = BUDGET
with open(os.path.join(RES, "summary.json"), "w") as f:
    json.dump(summary, f, indent=1, default=lambda x: None if x != x else x)
print(json.dumps(summary, indent=1, default=str))
