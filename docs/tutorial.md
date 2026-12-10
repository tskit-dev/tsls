---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.12
    jupytext_version: 1.9.1
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(sec_tutorial)=

# Tutorial

tsls matches a haplotype against a tree sequence with the Li and Stephens
model: the haplotype is a mosaic of the haplotypes of the nodes, copied
from one node at a time. The copy can switch to another node between two
sites (a recombination) and can differ from the node it copies at a site
(a mismatch). This tutorial works through one example: it builds a
haplotype that switches between two samples, and finds where it was copied
from.

## The tree sequence

Any {class}`tskit.TreeSequence` will do. Here we simulate one with
[msprime](https://tskit.dev/msprime):

```{code-cell}
import msprime
import numpy as np

import tsls

ts = msprime.sim_ancestry(
    10,
    population_size=1e4,
    sequence_length=1e5,
    recombination_rate=1e-8,
    random_seed=42,
)
ts = msprime.sim_mutations(ts, rate=1e-8, random_seed=42)
print(ts.num_samples, "samples,", ts.num_nodes, "nodes,", ts.num_sites, "sites")
```

## The index and the algorithms

A {class}`tsls.Index` holds what the HMM needs from the tree sequence. It
is built once and does not change. Each algorithm of the HMM is a class
that is made for an index and holds the working memory of its runs. The
first that we use is {class}`tsls.Viterbi`:

```{code-cell}
index = tsls.Index(ts)
viterbi = tsls.Viterbi(index)
```

The HMM works with alleles as integers. By default they are numbered at
each site as tskit does: 0 is the ancestral state, and the derived states
follow. `index.alleles` has a row of alleles for each site, and
`index.num_alleles` the number of alleles at each site:

```{code-cell}
print(index.alleles[:4])
print(index.num_alleles[:4])
```

## A haplotype

A haplotype is an int8 array with an allele for each site. With the default
numbering, the columns of {meth}`tskit.TreeSequence.genotype_matrix` are
the haplotypes of the samples. We make a haplotype that copies sample 3 up
to the middle site, and sample 12 from there on. One site is missing:

```{code-cell}
G = ts.genotype_matrix()
middle = ts.num_sites // 2
h = np.concatenate([G[:middle, 3], G[middle:, 12]]).astype(np.int8)
h[5] = tsls.MISSING_DATA
print("Switches to sample 12 at position", ts.sites_position[middle])
```

## The Viterbi path

{meth}`tsls.Viterbi.run` finds the most likely way to copy the haplotype
from the nodes. It takes the probability of a recombination between two
sites, and the probability of each of the other alleles at a site when
there is a mismatch. Each is one value, as here, or an array with a value
for each site. See {ref}`sec_likelihood_model` for the details.

```{code-cell}
match = viterbi.run(h, recombination=1e-3, mismatch=1e-3)
for left, right, parent in zip(match.left, match.right, match.parent):
    print(f"[{left:.0f}, {right:.0f}) is copied from node {parent}")
```

The result is a {class}`tsls.Path`. Its segments are listed **from
right to left** along the sequence. There are two segments, as we expect,
but two things differ from how we made the haplotype.

First, the nodes are not samples 3 and 12. The HMM copies from any node of
the tree sequence, and here each segment is copied from an ancestor of the
sample we used. The ancestor has the same alleles as the sample over the
segment, so the two are equally likely:

```{code-cell}
for left, parent in zip(match.left, match.parent):
    samples = list(ts.at(left).samples(parent))
    print("Node", parent, "is an ancestor of samples", samples)
```

Second, the switch is to the right of the middle site. Samples 3 and 12
have the same alleles at the sites in between, so that a switch at any of
them is equally likely:

```{code-cell}
switch = np.searchsorted(ts.sites_position, match.left[0])
print(np.array_equal(G[middle:switch, 3], G[middle:switch, 12]))
```

The match gives the range of these sites. The switch can be at the position
of any site from `match.left_min` to `match.left_max`, which includes the
site we switched at:

```{code-cell}
print(match.left_min[0], "<=", ts.sites_position[middle], "<=", match.left_max[0])
```

When several paths are equally likely, the one that is returned is not
specified.

`match.matched_haplotype` is the haplotype of the path, which has an allele
at every site. Here it only differs from our haplotype at the missing site:

```{code-cell}
differs = np.flatnonzero(match.matched_haplotype != h)
print("Sites:", differs)
print("Alleles:", index.alleles[differs, match.matched_haplotype[differs]])
```

To match only some of the sites, give {meth}`tsls.Viterbi.run` the first
site and one past the last site as `start` and `end`.

## Running an algorithm once

For one haplotype, {func}`tsls.viterbi` does the same in one call, given
the tree sequence. It builds the index and the Viterbi each time it is
called, so the classes are the way to run many haplotypes. There is a
function like it for each algorithm: {func}`tsls.viterbi_matrix`,
{func}`tsls.sample_path`, {func}`tsls.forward`, {func}`tsls.backward` and
{func}`tsls.allele_probabilities`.

```{code-cell}
once = tsls.viterbi(ts, h, recombination=1e-3, mismatch=1e-3)
print(np.array_equal(once.parent, match.parent))
```

## Copying probabilities

The forward and backward algorithms give the probability that each site
was copied from each node, over all the paths. They are
{class}`tsls.Forward` and {class}`tsls.Backward`, and a backward run is
given the normalisation factors of the forward run:

```{code-cell}
forward = tsls.Forward(index).run(h, 1e-3, 1e-3)
backward = tsls.Backward(index).run(h, 1e-3, 1e-3, forward.normalisation_factor)
P = forward.decode() * backward.decode()
print(P.shape)
print(forward.log_likelihood)
```

`P` has a row for each site and a column for each node, and each row sums
to one. These are the most probable nodes at the first site, the middle
site and the last site:

```{code-cell}
for site in [0, middle, ts.num_sites - 1]:
    nodes = np.argsort(P[site])[::-1][:4]
    print(f"Site {site}: nodes {nodes} with probabilities {np.round(P[site, nodes], 3)}")
```

At each end, the probability is shared between the nodes with the same
alleles as the sample that we copied. At the middle site it is spread over
the nodes of both segments, because the switch could be at any of several
sites.

Each algorithm returns a {class}`tsls.CompressedMatrix`, which stores few
values at each site. {meth}`~tsls.CompressedMatrix.decode` expands it to a
value for every node, which is only practical for a small tree sequence
like this one. For a large one, pass it the nodes that you need.

What is often wanted is a sum over nodes: the probability that a site was
copied from a node with each allele, which is what imputing a missing
allele needs. A {class}`tsls.AlleleProbabilities` returns these sums without storing
either matrix, so it is practical for a large tree sequence. It does
little work at the sites where the haplotype is {data}`tsls.MISSING_DATA`,
and so is fast for a haplotype with alleles at few of its sites:

```{code-cell}
sparse = np.full(ts.num_sites, tsls.MISSING_DATA, dtype=np.int8)
sparse[::10] = h[::10]
allele_probabilities = tsls.AlleleProbabilities(index)
Q, normalisation_factor = allele_probabilities.run(sparse, 1e-3, 1e-3)
print(Q.shape)
print(np.round(Q[:5], 3))
print(np.sum(np.log(normalisation_factor)))
```

`Q` has a row for each site and a column for each allele, numbered as
they are in a haplotype, and each row sums to one. The normalisation
factors are those of the forward algorithm, so the sum of their logs is
the log likelihood of the haplotype.

## Specifying the alleles

The default numbering suits haplotypes that come from the tree sequence
itself. For haplotypes from elsewhere, give the index the alleles, and
every allele is then its position among them:

```{code-cell}
alleles = ["A", "C", "G", "T"]
index = tsls.Index(ts, alleles=alleles)
print(index.alleles[:2])
print(index.num_alleles[:2])
```

Every site now has four alleles, and a haplotype can have any of them at a
site, whether or not a node has it there. The number of alleles at a site
changes the probability of a match (see {ref}`sec_likelihood_model`).

The alleles can also differ between sites: pass an array with a row for
each site, in the form of `index.alleles`, with empty strings after the
alleles of a site that has fewer than the others.

## Matching many haplotypes

A {class}`tsls.Viterbi` runs one match at a time. To match many haplotypes
in several threads, use a {class}`tsls.ViterbiManager`, which gives each
match a Viterbi of its own for the index. Here we match four haplotypes that
each switch between two samples chosen at random:

```{code-cell}
G = ts.genotype_matrix(alleles=tuple(alleles))
rng = np.random.default_rng(1)
haplotypes = []
for _ in range(4):
    a, b = rng.choice(ts.num_samples, size=2, replace=False)
    site = rng.integers(1, ts.num_sites)
    haplotypes.append(np.concatenate([G[:site, a], G[site:, b]]).astype(np.int8))

seeds = rng.integers(0, 2**64, size=len(haplotypes), dtype=np.uint64)


def run_match(viterbi, item):
    j, h = item
    return j, viterbi.run(h, 1e-3, 1e-3, seed=seeds[j])


with tsls.ViterbiManager(index, num_threads=2) as manager:
    matches = dict(manager.run(run_match, enumerate(haplotypes)))

for j in sorted(matches):
    match = matches[j]
    # Reverse the segments, so that they are from left to right
    print(j, match.left[::-1], match.parent[::-1])
```

The results arrive in the order that the matches finish, so the function
returns the number of the haplotype with its match. A haplotype is copied
from a single node when the two samples have the same alleles after the
switch.

Each call starts its own random generator. For independent draws across
haplotypes, the example assigns each haplotype a seed before starting the
workers. Even a single-segment match can copy a different node. Traceback
draws uniformly among all nodes tied at the final site, then among the
tied predecessors of each chosen node. A tie means the computed log costs
are equal. With the same version, method, inputs, settings and seed, the
path is reproducible regardless of which worker handles the haplotype.
Changing the method or settings can give a different path for the same
seed. Inspect `left_min` and `left_max` to see where each breakpoint of
that path can move.

## Drawing posterior copying paths

Use a {class}`tsls.PathSampler` to draw a copying path in proportion to its
weight for the observed haplotype. Supply a seed to reproduce the draw.

```{code-cell}
draw, log_likelihood = tsls.PathSampler(index).run(
    haplotypes[0], 1e-3, 1e-3, seed=42
)
print(draw.parent[::-1], log_likelihood)
```

The returned `log_likelihood` is the log of the sum of all path weights
in the window. It can differ from the log likelihood reported by
{meth}`tsls.Forward.run` when that method floors zero or very small
probabilities.

The rates determine how to interpret the segments. For example, sc2ts
calibrates Viterbi using switch odds per destination. With many possible
parents, these odds can imply a large total recombination probability. On
the sc2ts 100k panel a draw switched parent about 6,270 times for queries
that Viterbi copied from one node. The two matched haplotypes still agreed
at all but one to three sites. See {ref}`sec_posterior_paths` for the rate
conversion and example.
