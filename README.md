# Recombination-only sorting from one heterozygous founding pair

## Abstract

The "created heterozygosity" model proposes that many species descend from one founding pair
within about 4,500 years, the differences between them coming mostly from sorting the pair's
original heterozygosity rather than from new mutations. This project tests that idea with a
forward simulation. It starts from one diploid pair, passes chromosomes through meiosis with
real crossing-over on mouse, elephant and cat genetic maps, and tracks heterozygosity, fixed
differences, species counts and tree shape. Sorting gives as many diagnosable lineages as there
are isolated populations, but only if each is isolated before its variation fixes and stays
small: a lineage of *n* breeding animals becomes diagnosable after about 1.25 × *n*
generations. In 4,500 years that allows mouse lineages of up to about 5,000 animals but
elephant lineages of under about 140. One randomly mating population never split at any size,
and a nested tree appeared only when the splits themselves were nested. For the cat kind (2%
founder heterozygosity, 37 lineages, 4,365 years), 37 species with tiger-like heterozygosity
need every lineage isolated within the first few generations and held near 150 breeding cats,
and the lineages then differ at 1.1–1.3% of sites, not 2%. Adding mutation at published rates
changes these results very little.

This project asks one question with a simulation: **if a single founding pair carries a lot of
heterozygosity, can recombination and drift alone (no new mutations) sort that variation into
many distinct, nested groups, and how fast?** The framing is the "created heterozygosity" idea
(Jeanson & Lisle 2016): many species descend from one pair within about 4,500 years.

Everything starts from **one diploid pair**. Offspring get chromosomes by meiosis with real
crossing-over. The main runs have no mutation; a second set adds it at published rates
([With mutation](#with-mutation-december-2026-rerun)). Optional extras: migration, assortative mating and a
penalty on very high individual heterozygosity.

Short answer:

1. **Sorting can make as many diagnosable groups as there are isolated populations, but only
   if they are isolated before their variation has fixed.** A population of *n* breeding
   individuals becomes diagnosably distinct from its sisters after about **1.25 × n
   generations**. After that nothing new can be sorted. One randomly mating population never
   splits by itself.
2. **The groups are nested only if the splits were nested** and happened before fixation. A
   simultaneous split gives a star with no nesting.
3. **Founder heterozygosity sets how different the groups end up, not how fast they appear.**
   Recombination hardly changes the timing, but without it the tree is wrong and the number of
   possible genotypes is tiny.

What 4,500 years buys depends on the generation time (results below): mouse-like demes of up to
a few thousand can sort in time; elephant-like demes must stay under about **140 breeding
animals** for their whole history. For the cat kind (2% founder heterozygosity, 37 lineages,
4,365 years), 37 species with tiger-like heterozygosity are reachable only if every lineage was
isolated within the first few generations and held near 150 breeding cats ever since. Even then
the lineages differ from each other at only 1.1–1.3% of sites, not the founder's 2%
([details](#the-cat-kind-after-jeanson--lisle-2016)).

Adding mutation at published rates changes little: a typical gene ends up with about 10–40
versions across the whole cat kind and 1–2 inside each species, against about 50 inside a
species for a typical human gene today
([details](#with-mutation-december-2026-rerun)).

---

## How to run

```bash
pip install -r requirements.txt          # numpy, scipy, numba, matplotlib
python3 run_minimal.py                   # smoke test, 3 small scenarios, ~15 s
python3 run_experiments.py               # core experiments (about 1 h on 4 cores)
python3 run_experiments.py species cat   # mouse / elephant / cat runs (about 1.5 h)
python3 run_experiments.py mut_cat mut_species mut_rates   # with mutation (about 3 h)
python3 make_figures.py                  # figures/ and results/summary.json
```

`run_experiments.py` takes experiment names: `panmictic star hier recomb density alleles
assortative hetsel species cat elephant50 mut_cat mut_species mut_rates`. Finished runs are cached in `results/<experiment>/` and skipped
on a re-run; delete a file to redo it. Set `NPROC` to change the number of worker processes.

To try your own setting:

```python
from recsim.core import GenomeConfig
from recsim.scenarios import SimConfig, run
from recsim.genomes import cat_like, mouse_like, elephant_like

g = cat_like(founder_het=0.02)                      # or GenomeConfig(n_chrom=20, map_length_M=1.0, ...)
cfg = SimConfig(genome=g, scenario="star", n_demes=37, deme_size=150, n_found=10,
                n_generations=1149, verbose=True)   # add mut_rate=0.86e-8 for mutation
out = run(cfg)        # out["history"] is a list of per-checkpoint metric dicts
```

## Layout

| Path | What it is |
|---|---|
| `recsim/core.py` | genomes, founders, meiosis with crossing-over (numba), Wright–Fisher reproduction with two sexes, splits and migration |
| `recsim/metrics.py` | heterozygosity, fixed differences, operational species, UPGMA, cophenetic correlation, quartet tests, Fitch CI/RI with a shuffled null, true-tree comparison |
| `recsim/scenarios.py` | `SimConfig` and `run()`: panmictic, star and hierarchical scenarios |
| `recsim/mutation.py` | optional neutral mutation in 10 kb gene windows, and counts of gene versions |
| `recsim/genomes.py` | mouse-like, elephant-like and cat-like chromosome sets and map lengths |
| `run_minimal.py` | the minimal fast version |
| `run_experiments.py` | all experiment grids |
| `make_figures.py` | figures 1–9 and `results/summary.json` |
| `results/` | one JSON per run (metrics over time), a few `_trees.npz` distance matrices, `summary.json` |
| `figures/` | the nine figures described below |

## Model

**Genome.** Each haplotype is stored as founder labels (which of the 4 founder chromosomes
each marker came from). Only sites that differ among the founders are simulated; every other
site is identical in all descendants, because there is no mutation. Markers are spread along
each chromosome; crossovers are Poisson with the chromosome's map length in Morgans;
chromosomes assort independently. Founder alleles are biallelic by default (each variable site
has two alleles among the four founder copies), with a four-allele option.

**Founder heterozygosity** (`founder_het`, default 1%; 2% for the cat) is the fraction of sites
where one founder's two copies differ. It does not change the dynamics, because only variable
sites are simulated. It converts marker results into real numbers: the variable fraction of the
genome is `founder_het / 0.571` for biallelic founders, so the number of variable sites is that
times the genome size.

**Populations.** Wright–Fisher with two sexes (alternate males and females), each offspring
from a random female and male. Populations double each generation until they reach their
carrying capacity.

- *panmictic*: one population of size K.
- *star*: grows together for 3 generations, then splits at once into k isolated demes, each
  founded by 10 individuals and regrowing to *n*.
- *hierarchical*: binary fission every `split_interval` generations, 5 rounds, 32 demes whose
  true history is a nested tree. Each daughter is founded by 10 individuals.

**What is measured** (at log-spaced checkpoints):

- heterozygosity within individuals and within demes, relative to the founders;
- the fraction of founder-variable sites still polymorphic;
- **operational species**: two demes count as different species when at least 2% of the
  founder-variable sites are fixed (frequency ≥ 0.95 vs ≤ 0.05) for different alleles. For a
  sample of individuals: UPGMA clusters merged unless they meet the same fixed-difference test;
- **nesting**: cophenetic correlation, quartet four-point conflict (δ) and resolution, Fitch
  consistency and retention index (CI, RI) on informative sites, compared with the same sites
  shuffled among taxa (the null for "no hierarchy"); for nested splits, correlation with the
  true split tree and the fraction of true clades recovered by UPGMA.

**Generation times** used to turn generations into years:

| Animal | Years per generation | Generations in 4,500 years | Source |
|---|---|---|---|
| African savanna elephant | 25 | 180 | IUCN Red List assessment (generation length 25 years) |
| House mouse, wild | 0.72 | 6,250 | Geiger et al. 2018, *R Soc Open Sci* (263 days in a wild barn population) |
| House mouse, best case | 0.25 | 18,000 | lab generation of 9–11 weeks (Phifer-Rixey & Nachman 2015, *eLife*) |
| Cat, Frello's minimum | 2 | 2,183 in 4,365 years | Frello 2018, *ARJ* 11:57 |
| Domestic cat | 3.8 | 1,149 | Wang et al. 2022, *Mol Biol Evol* 39:msac147 (mean parental age) |
| Lion, tiger | ~5 | 873 | typical big-cat generation length |

**Chromosomes and maps.**

| Genome | Autosomes | Map (sex-averaged) | Genome size | Source |
|---|---|---|---|---|
| default | 20 | 1 Morgan each | 1 Gb | round numbers |
| mouse-like | 19 | 1,380 cM, per chromosome | 2.7 Gb | Cox et al. 2009, *Genetics* 182:1335 |
| elephant-like | 27 (25 acrocentric, 2 metacentric) | 1,885 cM **proxy** | 3.2 Gb | Houck et al. 2001; no elephant map exists, so 1.3 crossovers per acrocentric bivalent and 2.6 per metacentric are assumed |
| cat-like | 18 | 4,464 cM, per chromosome | 2.48 Gb | Li et al. 2016, *G3*; Buckley et al. 2020 |

---

## Results

Numbers are means over replicates (3 unless noted). `results/summary.json` holds all of them.

### 1. How many distinct groups form before the variation is sorted out?

**One random-mating population never becomes more than one species**, at any size, over
6,250 generations (K = 100 and 1,000). Its heterozygosity just decays:

- The first few generations are brother–sister matings, so heterozygosity falls fast to about
  **64% of the founders' by generation 5** and 62% by generation 10, even though about 94% of
  the founders' variable sites are still polymorphic.
- After that it decays at the drift rate, about exp(−t / 2N): 2.7% of the founders' level after
  6,250 generations at N = 1,000 (Figure 1).

**Isolated populations become diagnosable species on a clock set by their size.** With 16
demes split at once (Figure 2):

| Breeding individuals per deme | Generations until half the deme pairs are diagnosable | until all are |
|---|---|---|
| 25 | 32 | 41 |
| 50 | 60 | 70 |
| 100 | 115 | 152 |
| 200 | 248 | 283 |
| 400 | 504 | 504 |

That is **about 1.25 generations per individual** (fitted slope 1.25; 1.30 for all pairs).
Every deme ends up a distinct species, so in a star split the number of species is simply the
number of isolated demes.

**After fixation, sorting is over.** A deme that has fixed can be split again, but its daughters
are identical, so they never become distinct. The mouse-like nested run below shows this
directly: splits spaced 1,000 generations apart gave only about 4 species out of 32 demes.

**The upper limit is the number of isolated populations, not the genome.** With crossing-over
on many chromosomes the number of possible sorted genotypes is astronomically large. Without it
the limit is real: one chromosome with no crossing-over can only fix one of the 4 founder
copies, and 16 demes gave only 2–4 species (mean 3).

#### In years: mouse vs elephant over 4,500 years

The clock above turns into a maximum deme size that can sort within 4,500 years:

| Generation time | Generations | Largest deme that becomes diagnosable |
|---|---|---|
| elephant, 25 yr | 180 | about **144** breeding animals |
| mouse, wild, 0.72 yr | 6,250 | about **5,000** |
| mouse, best case, 0.25 yr | 18,000 | about **14,000** |

The runs with real mouse and elephant chromosome sets confirm it (Figure 7):

| Run (16 isolated demes, 4,500 years) | Years until half of the deme pairs are diagnosable | Species at 4,500 years | Heterozygosity left within a deme |
|---|---|---|---|
| elephant, 25 per deme | 800 | 16 of 16 | 2% of founders' |
| elephant, 50 | 1,550 | 16 of 16 | 10% |
| elephant, 100 | 2,800 | 16 of 16 | 24% |
| elephant, 200 | not reached | **1** | 37% |
| elephant, one population of 1,000 | n/a | 1 | 57% |
| mouse, 100 per deme | 85 | 16 of 16 | 0% |
| mouse, 400 | 340 | 16 of 16 | 0.03% |
| mouse, 1,000 (8 demes) | 836 | 8 of 8 | 3% |
| mouse, one population of 1,000 | n/a | 1 | 3% |

So within 4,500 years:

- **Reachable for mice:** many species from one pair, as long as the pair's descendants are
  split into isolated populations of up to a few thousand early on. Each mouse lineage then
  ends up nearly homozygous.
- **Elephants need tiny, isolated herds.** Each lineage must stay below about 140 breeding
  animals, cut off from the others, for the full 4,500 years. A herd of 200 does not finish
  sorting. Those that do sort have lost 75–98% of the founders' heterozygosity.
- **Not reachable by sorting alone in either:** new species after a lineage has fixed, or
  species that keep substantial heterozygosity of their own while being diagnosably distinct
  from each other. A large population stays one species.

### 2. Is the result a nested hierarchy or a star?

**It depends entirely on the history of splits** (Figures 3 and 4).

| Design (demes of 50) | Correlation with true split tree | True clades recovered | Retention index (shuffled null) | Quartet resolution |
|---|---|---|---|---|
| star: all 16 demes split at once | n/a | n/a | 0.22 (0.20) | 0.04 |
| nested splits every 2 generations | 0.88 | 86% | 0.34 (0.20) | 0.09 |
| every 10 generations | 0.96 | 100% | 0.46 (0.20) | 0.15 |
| every 30 generations | 0.97 | 100% | 0.68 (0.21) | 0.25 |
| every 60 generations | 0.95 | 100% | 0.87 (0.23) | 0.29 |

- A simultaneous split gives a **star**: the retention index is at the shuffled-null level and
  quartets are unresolved. Sorting does not invent hierarchy.
- Nested splits leave a **nested pattern that recovers the true tree**, and it is stronger the
  more variation is lost between successive splits.
- Elephant-like genome, splits every 30 generations (750 years), demes of 50: at 4,500 years all
  true clades recovered, correlation 0.98, RI 0.70 vs a null of 0.21, but only 16 of the 32
  demes are distinct yet, because the last split was only 57 generations earlier.
- Mouse-like genome, splits every 1,000 generations (720 years), demes of 200: each round fixed
  before the next split, so only about 4 groups are distinct and the later splits are invisible.

So a nested hierarchy can come from sorting, but it **records the order in which populations
were separated**, and only splits that happen before fixation leave a mark.

### 3. Sensitivity

**Founder heterozygosity only rescales.** Because only variable sites are simulated, the time
to species and the tree shapes are the same at any founder heterozygosity. What changes is how
different the species end up. For 16 demes of 50 at the end of the run, about 35% of the
founder-variable sites are fixed differences between a typical pair of demes; in a 1 Gb genome
that is:

| Founder heterozygosity | Fixed differences between two species |
|---|---|
| 0.01% | 170,000 |
| 0.1% | 1.7 million |
| 1% | 17 million |
| 10% | 170 million |

Two lineages sorted from one pair can never differ at more sites than the pair carried.

**Recombination barely changes the timing but is needed for a correct tree** (Figure 5; star
and nested designs, demes of 50):

| Map length per chromosome | Generations to half the pairs diagnosable | True clades recovered (nested design) |
|---|---|---|
| 0 (no crossing-over, 20 chromosomes) | 67 | 29% |
| 0.1 M | 63 | 83% |
| 0.5 M | 60 | 96% |
| 1 M | 60 | 100% |
| 3 M | 60 | 100% |
| free recombination | 60 | 100% |
| 1 chromosome, no crossing-over | 203 (only 2–4 species possible) | n/a |

Marker density (25, 100 or 400 markers per chromosome) made no difference (60 generations
each). Four distinct founder haplotypes instead of biallelic sites: 70 generations.

**Optional selection did not change the picture** (Figure 6):

- Assortative mating (offspring only from parents closer than a threshold) can split one
  population into 2 or 3 diagnosable groups for a while: at a threshold of 0.25 one of two
  replicates held 2 groups for about 220 generations, but they merged again in every run.
  Stricter thresholds stopped the population growing (it stayed at 8 individuals). No lasting
  species.
- A viability penalty on very heterozygous individuals sped up the loss of heterozygosity only
  slightly (34% → 27% of founders' after 400 generations) and made no species.

## The cat kind (after Jeanson & Lisle 2016)

**Setup** (`run_experiments.py cat`, Figure 8). Jeanson & Lisle set the cat-kind founder's
heterozygosity to the tiger–domestic cat SNV difference divided by the cat genome size, and
Jeanson elsewhere gives about 50 million differences between the founder's two genome copies.
On a 2.48 Gb genome that is about **2%** (our division; the paper's own felid results section
was not read). The runs use:

- one founding pair at 2% heterozygosity, real cat autosomes and map (18 autosomes, 4,464 cM);
- **4,365 years**, at 2 years per generation (Frello's minimum, 2,183 generations), 3.8 years
  (domestic cat, 1,149) or 5 years (lion and tiger, 873);
- either **37 lineages all isolated at generation 3** (the most generous case: only 16 cats
  exist then, and each lineage is founded by 10 of them) or **32 lineages from 5 rounds of
  nested splits** every 10 or 50 generations;
- each lineage regrows to 50, 150 or 500 breeding cats and stays there, with no gene flow;
- and, for comparison, one randomly mating population of 1,000.

Modern values compared: tiger 0.049–0.073% and lion 0.048–0.058% heterozygosity (Cho et al.
2013, the data Jeanson used), 30–40 times below 2%; felids overall 0.006–0.322% (Meeus et al.
2025).

**Species.** Every isolated design produced all 37 (or 32) diagnosable lineages within 4,365
years, at every generation time. At 3.8 years per generation, 37 lineages of 50 were distinct
after about 250 years, of 150 after about 700 years, and of 500 after about 2,300 years. One
population of 1,000 stayed one species.

**Heterozygosity left within a lineage after 4,365 years** (tiger today: 0.05–0.07%):

| Lineage size | 5 yr per generation | 3.8 yr | 2 yr |
|---|---|---|---|
| one population of 1,000 | 0.76% (3× drop) | 0.66% (3×) | 0.40% (5×) |
| 500 per lineage | 0.33–0.49% (4–6×) | 0.25–0.38% (5–8×) | 0.09–0.13% (15–23×) |
| **150 per lineage** | **0.047–0.067% (30–44×)** | 0.019–0.027% (75–106×) | 0.001% |
| 50 per lineage | about 0% | 0% | 0% |

(Ranges span the star and nested designs.) Under drift alone, heterozygosity falls by
exp(−t / 2N), so matching the tiger's 30–40-fold drop needs each lineage to have averaged
about **120–130 breeding cats at 5-year generations, 155–175 at 3.8 years, or 290–330 at
2 years**, for the whole 4,365 years.

**Divergence between lineages** settled at **1.1–1.3% of sites** (37 at once: 1.26%; nested:
0.9–1.2%), never the founders' 2%. Two lineages that fix the same founder copy of a stretch of
chromosome don't differ there, so sorting can only give lineages that differ at a fraction of
the founder's heterozygosity: about three-quarters at most, about 60% in these runs. Matching a
2% tiger–cat difference by sorting alone would need a founder near 3% (our estimate from the
runs; not simulated). Mutation at the cat rate adds only about 0.001% per lineage over 1,149
generations.

**Nesting.** Nested splits gave a tree that matched the true split history (97–100% of true
clades recovered, correlation 0.95–0.98; retention index 0.39–0.82 against a null of 0.20–0.22).
The 37-at-once design gave no nesting (retention index 0.22–0.23 against a null of 0.20;
quartet resolution 0.03).

**What this means for the cat-kind model.** With the most favourable assumptions (lineages
isolated within about 10 years of the founding pair, no gene flow ever, each held near 150
breeding cats for 4,365 years, 5-year generations) one pair at 2% can give 37 diagnosable
lineages with tiger- and lion-like heterozygosity. Three things it cannot give by sorting:

1. lineages that differ from each other by as much as the founder's own heterozygosity (the 2%
   the model starts from);
2. a felid that is still highly heterozygous (ocelot 0.32%) and also diagnosably distinct from
   the rest, unless its lineage was kept small for most of the time and large only recently;
3. any nesting beyond the order in which the lineages were separated, and only for splits made
   before each lineage fixed (in the first few hundred years for lineages of 150).

## With mutation (December 2026 rerun)

**Short answer.** At published mutation rates, mutation adds almost nothing in 4,500 years. A
typical gene in the cat kind goes from at most 4 versions to about **10–40 versions across all
37 species together**, and stays at **1–2 versions inside each species**. Today a typical human
gene has about 50 versions in 57 people, and HLA-B has over 11,000. Getting there in 4,365
years would take a mutation rate several hundred to a thousand times the measured one.

The recombination-only results above are unchanged. These runs are new and live in
`results/mut_cat/`, `results/mut_species/` and `results/mut_rates/`.

### How mutation was added

- **Neutral, infinite sites.** Each new mutation is at a new site and has no effect on fitness.
- **Gene windows.** 500 windows of 10 kb (5 Mb in all) are placed at random marker positions.
  A window is short enough that it is inherited whole, so a "version" of a gene is one founder
  copy plus whatever new mutations it has picked up. The founders' 4 copies are the starting
  versions.
- **Counting versions.** At each checkpoint, 100 animals per lineage (200 gene copies) are
  sampled, and distinct 10 kb sequences are counted per window, inside each lineage and across
  the whole kind (37 lineages = 7,400 copies).
- **Checks.** Test runs at high rates match theory: diversity inside a population ≈ 4Nu,
  divergence between isolated populations ≈ 2ut, and substitutions per lineage ≈ u(t − 4N).
- Species are still called from the founder markers, as before, so the species counts can be
  compared directly. Mutation is not allowed together with migration or selection in this
  version.

| Animal | Rate per site per generation | Source |
|---|---|---|
| Cat | 0.86 × 10⁻⁸ | Wang et al. 2022, 11 cat trios (95% CI 0.75–0.97) |
| Mouse | 0.54 × 10⁻⁸ | Uchimura et al. 2015 (Lindsay et al. 2019: 0.39, range 0.35–0.54) |
| Elephant | 1.26 × 10⁻⁸ (proxy) | No pedigree estimate exists. Palkopoulou et al. 2018 assumed 0.406 × 10⁻⁹ per year × 31-year generations, and call it highly uncertain. The mammal average is 0.80 × 10⁻⁸ (Bergeron et al. 2023). |

### Versions per gene, with and without mutation

Cat kind at 1,149 generations (4,365 years at 3.8 years per generation). "Founder only" is the
same count ignoring the new mutations, which is what the recombination-only model can give.

| Cat scenario | Species | Across the kind: founder only → with mutation (max) | Inside one species: founder only → with mutation |
|---|---|---|---|
| 37 lineages of 50 | 37 | 3.5 → 9.9 (18) | 1.00 → 1.09 |
| 37 lineages of 150 | 37 | 3.5 → 16.4 (30) | 1.04 → 1.34 |
| 37 lineages of 500 | 37 | 3.6 → 34.4 (54) | 1.58 → 2.36 |
| 32 nested lineages of 150, splits every 10 gens | 32 | 3.3 → 14.3 (24) | 1.03 → 1.32 |
| 32 nested lineages of 500, splits every 10 gens | 32 | 3.4 → 30.3 (47) | 1.40 → 2.20 |
| 32 nested lineages of 50, splits every 50 gens | 32 | 2.6 → 7.6 (15) | 1.00 → 1.09 |
| one population of 1,000 | 1 | 2.2 → 4.1 (11) | 2.2 → 4.1 |

Mouse (6,250 generations, 4,500 years) and elephant (180 generations, 4,500 years):

| Scenario | Species | Across the kind: founder only → with mutation | Inside one species |
|---|---|---|---|
| Mouse, 16 lineages of 100 | 16 | 3.4 → 9.5 | 1.00 → 1.12 |
| Mouse, 16 lineages of 400 | 16 | 3.3 → 14.9 | 1.00 → 1.50 |
| Mouse, 8 lineages of 1,000 | 8 | 3.0 → 13.5 | 1.08 → 2.23 |
| Mouse, nested, 200 per lineage | 4 | 1.7 → 14.3 | 1.00 → 1.25 |
| Mouse, one population of 1,000 | 1 | 1.1 → 2.6 | 1.1 → 2.6 |
| Elephant, 16 lineages of 25 | 16 | 3.4 → 4.4 | 1.05 → 1.11 |
| Elephant, 16 lineages of 100 | 16 | 3.5 → 7.4 | 1.81 → 2.03 |
| Elephant, 16 lineages of 200 | 1 | 3.6 → 9.8 | 2.37 → 2.75 |
| Elephant, one population of 1,000 | 1 | 3.4 → 5.2 | 3.4 → 5.2 |

What this shows:

- **Inside a species, mutation barely moves the count.** Sorting drives each lineage toward one
  version per gene, and in 4,500 years mutation adds a fraction of a version back. Real species
  carry dozens of versions of a typical gene.
- **Across the kind, the count rises** because each lineage collects its own rare new
  versions, but it stays in the tens. It is highest when lineages are larger, which is exactly
  when founder variation sorts least, so the two goals pull against each other.
- **Species counts are the same as without mutation.** Isolated lineages sort as before; the
  new mutations are too few to change which lineages are diagnosable.

### How much mutation adds to divergence

Between cat lineages after 4,365 years, sorted founder variation gives 0.9–1.2% divergence and
new mutations add **0.002%**, about one part in 600 (figure 9, panel D). Each cat lineage fixes
about 0.0005–0.0009% new mutations of its own, i.e. roughly 1,000–21,000 across the genome
depending on lineage size, against about 50 million founder differences. Two cat lineages
differ by a new fixed mutation in roughly 1 gene (10 kb) in 10. Mouse lineages gain 0.007% new
divergence in 6,250 generations against 0.63% from sorting; elephant lineages gain 0.0004%.

The earlier estimate in the caveats (about 0.001% per copy at the cat rate) holds: rate ×
generations = 0.00099%, and the simulated lineages fix about half to most of that.

### Simulated substitution rate vs published long-term rates

For neutral mutations the substitution rate equals the mutation rate once a population is
older than about 4N generations, and the runs reproduce that (figure 9, panel C).

| Animal | Simulated substitutions per site per year, per lineage | Published long-term rate |
|---|---|---|
| Mouse (lineages of 100) | 7.0 × 10⁻⁹ | ~7.1 × 10⁻⁹ (mouse–rat, ~17% divergence over ~12 million years; Lindsay et al. 2019) |
| Cat (lineages of 50–150) | 1.1–1.9 × 10⁻⁹ (approaching 2.3 × 10⁻⁹ = u ÷ 3.8 yr) | ~1.5 × 10⁻⁹ (cat–tiger, 1.2–2.1; Wang et al. 2022) |
| Elephant (lineages of 25) | 0.2 × 10⁻⁹ (approaching 0.5 × 10⁻⁹) | none independent: published elephant dates are computed from an assumed rate |

So the simulation's own fixation rate per year matches the published long-term rates for mouse
and cat. The difference is time: at those rates, mouse–rat divergence (17%) and cat–tiger
divergence (a few percent) take millions of years; 4,500 years gives a few thousandths of a
percent.

### What mutation rate would reach today's counts?

Cat, 37 lineages of 150, at 1,149 generations, with the rate raised:

| Rate | Across the kind | Inside one species | New-mutation divergence between lineages |
|---|---|---|---|
| measured (0.86 × 10⁻⁸) | 16 | 1.3 | 0.002% |
| 10× | 120 | 3.7 | 0.02% |
| 100× | 740 | 20 | 0.2% |
| 1,000× | 3,200 (sample limit 7,400) | 87 | 2.0% |

A 10,000× run was set up but stopped after more than an hour; the 1,000× run already answers
the question.

Today: a typical human gene has about 50 versions in 57 genomes (Hoehe et al. 2014), and
HLA-A, -B and -C have 9,457, 11,328 and 9,580 named alleles (IPD-IMGT/HLA). In cats, 20
domestic cats alone carried 32 FLA class I and 16 FLA-DRB alleles (Okano et al. 2020).

To reach a typical gene's 50 versions inside each species in 4,365 years takes roughly **300 to
1,000 times** the measured cat rate. At 1,000× every cat would carry about 20,000 new mutations
per generation instead of about 20, and the new mutations alone would make lineages 2%
divergent, as much as the founder variation. HLA-sized numbers also need balancing selection,
which this model does not include.

## Figures

| File | Shows |
|---|---|
| `fig1_heterozygosity.png` | heterozygosity and polymorphism over time in one population |
| `fig2_species.png` | species over time for 16 isolated demes, and time to species vs deme size |
| `fig3_trees.png` | dendrograms of individuals early, midway and late |
| `fig4_nesting.png` | nesting statistics: star vs nested splits |
| `fig5_sensitivity.png` | recombination, marker density and founder heterozygosity |
| `fig6_optional_selection.png` | assortative mating and a heterozygosity penalty |
| `fig7_mouse_vs_elephant.png` | mouse-like and elephant-like genomes over 4,500 years |
| `fig8_cat_kind.png` | the cat kind over 4,365 years |
| `fig9_mutation.png` | with mutation: versions per gene across the kind and inside a species, substitutions vs rate × time, and how much of the divergence between cat lineages is new mutation |

## Caveats

- **Synthetic founders.** The founders are random haplotypes with the stated heterozygosity,
  not real genomes. Real founder variation would be in linkage blocks, which would make sorting
  more like the low-recombination runs.
- **The elephant map is a proxy.** No elephant genetic map has been published.
- **Mutation is in a separate set of runs.** The main results have no mutation. The mutation
  runs (see [With mutation](#with-mutation-december-2026-rerun)) confirm that it adds about
  0.001% per copy in 4,365 years. They cover 500 windows of 10 kb, assume neutral mutations
  and no balancing selection, use a proxy rate for elephant, and count versions in samples of
  200 copies per lineage, so a kind-wide count cannot exceed 7,400. There is still no gene
  conversion or selection on traits.
- **Ideal isolation.** Demes are perfectly isolated unless migration is turned on, and constant
  in size after regrowth. Any gene flow slows or stops sorting.
- **"Species" here means diagnosable by fixed genetic differences**, not reproductive isolation.
  Nothing in the model makes two sorted lineages unable to interbreed.
- The 2% founder heterozygosity for the cat is derived from Jeanson's numbers (see below); his
  own felid fold-drop results were not checked against the original paper's results section.

## Conclusion

Within this model, one heterozygous pair can give rise to many diagnosable lineages in 4,500
years. Whether it does depends on the populations' history, not on recombination or on how
heterozygous the founders were:

- **Isolation has to come first, and early.** Sorting turns variation that already exists into
  fixed differences between populations that are already separate. It never split a
  population: one randomly mating population stayed one species at every size tried, so every
  species here comes from an isolation event the model was given.
- **Each lineage has to stay small for the whole time.** Becoming diagnosable takes about
  1.25 × *n* generations, so the generations available set the largest lineage: about 5,000
  for mice, about 140 for elephants, and near 150 for cats if they are also to end with
  tiger-like heterozygosity. Fifty isolated elephant herds became 50 species only at herd sizes
  of 100 or fewer (`results/elephant50/`: 50 of 50 at 50 and 100 animals, 44–49 at 140, and 1
  at 200).
- **Nesting only records the order of separation.** A nested tree appears when lineages split
  in stages, each before the earlier group had fixed. Splits after fixation leave no trace, and
  splitting all at once gives a star.
- **Sorting limits how different the lineages become.** Lineages that fix the same founder
  copy of a stretch of chromosome do not differ there, so they end up differing at a fraction
  of the founders' heterozygosity: 1.1–1.3% of sites from a 2% cat founder.
- **Mutation at measured rates does not make up the difference.** Over 4,365 years it adds
  about 0.002% divergence between cat lineages and leaves 1–2 versions of a typical gene inside
  each species, against about 50 for a typical human gene today. Reaching that would take 300
  to 1,000 times the measured cat mutation rate.

So the arithmetic of sorting does not rule the model out, but it ties it to a specific history:
dozens of small, completely isolated populations founded within the first few generations and
kept small for thousands of years. That history leaves species with little variation of their
own and with less divergence between them than the founders started with. Whether real
populations had such a history, judged by their sizes, gene flow and the order of species in
the fossil record, is a question this simulation does not answer.

## Sources

- Jeanson N.T. & Lisle J. 2016. On the origin of eukaryotic species' genotypic and phenotypic
  diversity. *Answers Research Journal* 9:81–122.
- Jeanson N.T. 2016. Getting enough genetic diversity. answersingenesis.org (about 50 million
  differences between the cat-kind founder's two genome copies).
- Frello S. 2018. No replacement of Darwin. *ARJ* 11:57–62; Jeanson's reply, *ARJ* 11:63–83.
- Cho Y.S. et al. 2013. The tiger genome and comparative analysis with lion and snow leopard
  genomes. *Nature Communications* 4:2433 (tiger heterozygosity 0.049–0.073%, lion
  0.048–0.058%).
- Meeus et al. 2025. Genomic diversity in felids (felid heterozygosity 0.006–0.322%).
- Li G. et al. 2016. A high-resolution SNP array-based linkage map ... domestic cat. *G3*.
- Buckley R.M. et al. 2020. A new domestic cat genome assembly. *PLOS Genetics*.
- Wang R.J. et al. 2022. De novo mutations in domestic cat ... (mutation rate 0.86 × 10⁻⁸ per
  site per generation; mean parental age 3.8 years). *Mol Biol Evol* 39:msac147.
- Cox A. et al. 2009. A new standard genetic map for the laboratory mouse. *Genetics* 182:1335.
- Geiger M. et al. 2018. A longitudinal study of phenotypic changes in early domestication of
  house mice. *R Soc Open Sci*.
- Phifer-Rixey M. & Nachman M.W. 2015. Insights into mammalian biology from the wild house
  mouse. *eLife* 4:e05959.
- Houck M.L. et al. 2001. Comparative cytogenetics of the African and Asiatic elephants.
  *Cytogenet Cell Genet* 93:249.
- Segura J. et al. 2013. Evolution of recombination in eutherian mammals. *Proc R Soc B*.
- Palkopoulou E. et al. 2018. A comprehensive genomic history of extinct and living elephants.
  *PNAS* (genome size 3.2 Gb).
- Uchimura A. et al. 2015. Germline mutation rates and the long-term phenotypic effects of
  mutation accumulation in wild-type laboratory mice. *Genome Research* 25:1125.
- Lindsay S.J. et al. 2019. Similarities and differences in patterns of germline mutation
  between mice and humans. *Nature Communications* 10:4053.
- Bergeron L.A. et al. 2023. Evolution of the germline mutation rate across vertebrates.
  *Nature* 615:285.
- Hoehe M.R. et al. 2014. Multiple haplotype-resolved genomes reveal population patterns of
  gene and protein diplotypes. *Nature Communications* 5:5569.
- Robinson J. et al. IPD-IMGT/HLA Database, release 3.66 statistics (HLA-A 9,457, HLA-B
  11,328, HLA-C 9,580 alleles).
- Okano M. et al. 2020. *Frontiers in Genetics* 11:750 (feline leukocyte antigen alleles in
  domestic cats).

## License

MIT. See [LICENSE](LICENSE).
