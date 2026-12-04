"""
Mouse-like and elephant-like genome layouts.

Mouse: 19 autosomes, sex-averaged map lengths (cM) from Cox et al. 2009, Genetics 182:1335,
  Table 1 (revised Shifman map; span between outermost shared markers, so slightly short).
  Autosomal total 1,380 cM.  Genome ~2.7 Gb.

Elephant (African savanna, Loxodonta africana): 2n = 56, i.e. 27 autosome pairs, 25 acrocentric
  and 2 metacentric (Houck et al. 2001, Cytogenet Cell Genet 93:249).  Genome ~3.2-3.3 Gb.
  NO published elephant genetic map was found.  PROXY used here: 1.3 crossovers per bivalent on
  each acrocentric and 2.6 on each metacentric (i.e. a bit more than the obligate one crossover per
  arm seen across mammals; Segura et al. 2013 report Afrotheria have the lowest MLH1 counts).
  Map length per gamete = crossovers per bivalent / 2: 0.65 M (acro), 1.30 M (meta);
  total 1,885 cM, about 0.58 cM/Mb.  This is an assumption, not a measurement.
"""
from .core import GenomeConfig

MOUSE_CM = [96.55, 101.82, 78.83, 84.13, 86.97, 76.69, 87.05, 73.96, 71.46, 75.29,
            80.85, 61.00, 64.85, 61.37, 56.40, 54.73, 58.56, 56.67, 53.24]
ELEPHANT_M = [1.30, 1.30] + [0.65] * 25


def mouse_like(**kw):
    d = dict(map_lengths_M=[x / 100 for x in MOUSE_CM], markers_per_chrom=100,
             genome_size_bp=2.7e9, label="mouse-like")
    d.update(kw)
    return GenomeConfig(**d)


def elephant_like(**kw):
    d = dict(map_lengths_M=ELEPHANT_M, markers_per_chrom=100, genome_size_bp=3.2e9,
             label="elephant-like")
    d.update(kw)
    return GenomeConfig(**d)


# Domestic cat (Felis catus): 2n = 38, 18 autosomes.  Sex-averaged autosomal map lengths (cM),
# Li et al. 2016, G3 (doi 10.1534/g3.116.028746), Table 1; total 4,464 cM (1.9 cM/Mb).
# Genome 2.48 Gb (Felis_catus_9.0, Buckley et al. 2020).
CAT_CM = [414.6, 315.8, 275.5, 305.4, 267.2, 278.0, 276.0, 424.1, 244.0, 231.5, 208.5,
          199.6, 216.5, 204.9, 159.6, 126.9, 158.3, 157.1]


def cat_like(**kw):
    """Cat-kind founder after Jeanson & Lisle 2016 (Answers Research Journal 9:81-122): founder
    heterozygosity set to the tiger-cat SNV difference divided by the cat genome size; Jeanson
    (2016, answersingenesis.org) gives about 50 million differences between the founder's two
    genome copies, i.e. about 2% of a 2.48 Gb genome."""
    d = dict(map_lengths_M=[x / 100 for x in CAT_CM], markers_per_chrom=100,
             genome_size_bp=2.48e9, founder_het=0.02, label="cat-like")
    d.update(kw)
    return GenomeConfig(**d)
