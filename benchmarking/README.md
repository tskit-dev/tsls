# tsls benchmarks

Benchmarks for tsls's Viterbi algorithm on two kinds of workload:

- **sc2ts:** query haplotypes matched against the sc2ts SARS-CoV-2 ARG and
  sub-ARGs of it, with sc2ts's model.
- **tsinfer:** the ancestor and sample matching of a tsinfer 1.0 inference
  of 1000 Genomes chr20p, with tsinfer's model, replayed one HMM call at a
  time. The paths tsinfer found are the ground truth.

tsls replaced the Li and Stephens engines in tsinfer ("tsinfer-hmm") and
tskit ("tskit-hmm"), which were developed and compared in this directory
until October 2026. The final comparison with tsinfer-hmm is
[below](#final-comparison-with-tsinfer-hmm-october-2026). The engines, the
comparison scripts and the full record of how tsls got there (the previous
version of this README) are in the git history, at commit `1d70724`.

## Setup

```
uv sync --group test
uv run pytest
```

Input data goes in `data/`, which is not tracked by git. Results go in
`results/` and callgrind output in `callgrind/`, which aren't tracked
either.

## Tools

- `bench.py`: the main benchmark. It matches the queries of each workload
  (listed in `bench.WORKLOADS`) several times, keeps the best time for each,
  and prints a markdown table of the time, the Viterbi's memory and
  traceback size, and for the tsinfer workloads the number of queries for
  which tsls found tsinfer's path. Run it on an otherwise idle machine,
  pinned to one core:

  ```
  taskset -c 3 uv run python bench.py
  taskset -c 3 uv run python bench.py --quick
  ```

- `run.py`: matches a set of queries, writing one CSV row per query with
  the path, mismatches, times and statistics. `tsinfer_summary.py`
  summarises results on the tsinfer workloads against the paths tsinfer
  found.
- `ab.py`: compares builds of the extension (each a directory holding
  `_tsls*.so`, put first on `PYTHONPATH`), with paired runs of
  `profile_samples.py` (chr20p samples) or `profile_sc2ts.py` (sc2ts
  queries), pinned to one core, keeping the best time per query, and
  checks that the paths are the same.
- `callgrind.py measure`: counts the instructions in `Viterbi.run` on the
  tsinfer workloads, with setup run uninstrumented, optionally against the
  counts of another build (`--baseline-dir`).

`matcher.Matcher` sets tsls up for a workload's model (see its docstring).
`bench.py`, `ab.py`, `profile_samples.py` and `profile_sc2ts.py` take
`--model` to run another of tsls's likelihood models
(`docs/likelihood_model.md`) in place of its default.

## sc2ts workloads

### 1. Prepare the ARG

The sc2ts ARG is `data/sc2ts_viridian_v2.2.trees.tsz`.

```
uv run python prepare.py data/sc2ts_viridian_v2.2.trees.tsz data/sc2ts_bench.trees
```

This deletes the 75 sites with non-ACGT states (deletions coded as `-`),
and adds the vestigial root edge 0 → 1. (Both were needed by the engines
tsls was compared with, and are kept so that results stay comparable.) The
result has 3.4M nodes, 510 trees and 29,565 sites.

### 2. Make sub-ARGs

```
uv run python subargs.py data/sc2ts_bench.trees data/subargs
```

This writes nested sub-ARGs for measuring how tsls scales with ARG size,
by default with 10k, 30k, 100k, 300k and 1M samples. Each sub-ARG is the
ARG "as of" an earlier date: all nodes at least as old as a time cutoff.

- Parts of the ARG that are no longer ancestral to any remaining sample
  are pruned. These are ancestors that sc2ts only added later, along with
  their descendants.
- All sites are kept, so any query set can be run against any sub-ARG.
- Node IDs change, so each sub-ARG has a `.node_ids.npy` file giving each
  node's ID in the full ARG. `queries.py` and `run.py` report node IDs
  (`nodes`, `parents`) as full-ARG IDs, so they are comparable across
  sub-ARGs.

### 3. Generate queries

To measure scaling with a fixed set of queries, generate them from the
smallest sub-ARG. Its samples are in every larger sub-ARG, so every query
is valid for all of them:

```
uv run python queries.py data/subargs/sc2ts_bench_n10000.trees data/queries_scaling \
    --num-nodes 10 --divergence 0,1,2,5,10 --num-recombinants 10
```

Queries are written to `queries.npz`, which holds the haplotype matrix `H`
(int8, A=0 C=1 G=2 T=3, -1 missing) and the site positions. `queries.csv`
holds one row of metadata per query. There are two kinds of query:

- `copy`: the haplotype of a random sample node with `k` random mutations
  added. The source node stays in the ARG, so a k=0 query has an exact
  match.
- `recombinant`: a mosaic of two random sample nodes, A|B (one breakpoint)
  or A|B|A (two breakpoints), with k mutations added. Each segment has at
  least 2 sites at which the parents differ.

Metadata columns: `nodes` (the source or parents), `k`, `mutated_sites`,
`breakpoints` (site indexes), `breakpoint_intervals`, `parent_diff` and
`segment_diffs`. A breakpoint `b` in the interval `(lo, hi]` gives the same
haplotype as any other breakpoint in that interval.

### 4. Model

The model is sc2ts's, with `--num-mismatches` (default 3) mismatches
costing about the same as one recombination (`matcher.solve_num_mismatches`,
copied from sc2ts). sc2ts gives the odds of switching to a given node,
rho, and tsls is given `r = tsls.recombination_probability(rho, n)`, which
has the same Viterbi paths. sc2ts matches each sample first with a
threshold of k = 0 and then k = 1 mismatches, and reruns those that fail
exactly. With `--mismatch-threshold k`, tsls prunes at the exact threshold
for k mismatches (`tsls.path_threshold`). `bench.py`'s `_k1` workloads use
k = 1, and the others are exact.

```
uv run python run.py data/subargs/sc2ts_bench_n100000.trees data/queries_scaling \
    -o results/sc2ts_n100k.csv
```

## tsinfer workloads: 1000 Genomes chr20p

### Data

A colleague ran tsinfer at commit `cb5017e` on the 1000 Genomes high
coverage chr20p (3,202 individuals, 580,909 inference sites), with the
parameters in `full_inference.toml`: `rho = 0.01` and `mu = 1e-20` for both
ancestors and samples, no path compression, and tsinfer's defaults of
`weight_by_n=True` and no likelihood threshold. The data are in
`data/tgp_chr20p/` (see `data/tgp_chr20p/README.md`):

- `tgp_chr20p_inferred_ancestors.zarr`: the 432,851 ancestors.
- `tgp_chr20p_inferred_ancestors.trees`: the ancestors tree sequence
  (433k nodes, 4.2M edges).
- `tgp_chr20p_samples_masked.zarr`: the sample genotypes.
- `tgp_chr20p_inferred_samples_raw.trees`: the result of matching the
  6,404 sample haplotypes, before post-processing.
- `partial_ancestor_match/`: the tree sequence before group 84
  (`before.trees`), the group's ancestors and the result (`after.trees`).

### 1. Compute the match groups

The tree sequences do not record which nodes were matched in which group,
so we recompute the groups with tsinfer's own code. This needs a tsinfer
checkout at `../../tsinfer`, and runs in its environment so that tsinfer is
not a dependency of the benchmarks:

```
uv run --project ../../tsinfer python tsinfer_groups.py data/tgp_chr20p
```

This writes `data/tgp_chr20p/match_jobs.csv`: 439,255 jobs in 1,487 groups
(groups 0–1485 for the ancestors, and group 1486 for the samples).

### 2. Make workloads

```
uv run python tsinfer_data.py ancestors data/tgp_chr20p 1485 data/tgp_chr20p/ancestors_g1485 --num-queries 500
uv run python tsinfer_data.py samples data/tgp_chr20p data/tgp_chr20p/samples --num-queries 200
```

- `ancestors GROUP`: the ancestors of one group (all of them by default),
  matched against the tree sequence before the group: the ancestors tree
  sequence cut at the group's first node.
- `samples`: a random subset of the sample haplotypes, matched against the
  full ancestors tree sequence.

Each workload directory holds `reference.trees`, the queries, a
`model.json` with tsinfer's parameters, and `tsinfer_group.json` with the
time and memory tsinfer recorded for the whole group. Haplotypes are
encoded as in tsinfer (0 ancestral, 1 derived, -1 missing), and each query
is matched over its window of non-missing sites. `queries.csv` has the path
tsinfer found (`truth_parents`, `truth_breakpoints`).

### 3. Run and summarise

```
uv run python run.py data/tgp_chr20p/ancestors_g1485/reference.trees \
    data/tgp_chr20p/ancestors_g1485 -o results/tgp_chr20p_ancestors_g1485.csv
uv run python tsinfer_summary.py \
    results/tgp_chr20p_ancestors_g1485.csv data/tgp_chr20p/ancestors_g1485
```

### Recombination maps

tsinfer can set a source's `recombination_rate` to a rate per bp or a
HapMap genetic map, giving per-site recombination probabilities with
Haldane's map function (`tsls.recombination_probabilities`).
`run.py --recombination-rate RATE_OR_MAP` (with an optional `--mismatch`)
reruns a workload with these probabilities in place of the `model.json`
rho. To get the HapMap II GRCh38 chr20 map:

```
uv run --with stdpopsim python genetic_map.py data/genetic_maps/chr20_HapMapII_GRCh38.txt
```

`bench.py`'s `samples_map` workloads use this map.

## The likelihood models (December 2026)

tsls has three likelihood models (`docs/likelihood_model.md`). These are
the workloads above in each of them, with the scripts' `--model`.

**sc2ts.** The switch odds are the same in every model
(`matcher.Matcher` converts them with the model's number of nodes), and no
node leaves an sc2ts tree, so the three models are one model. The paths
are the same, and so are the times, to within noise:

| workload | queries | paths the same as `all_nodes` | time (s): all / tree / conserving |
|---|---|---|---|
| sc2ts n100k, k = 1 | 10 | 10, 10 | 0.203 / 0.200 / 0.201 |
| sc2ts n100k exact | 10 | 10, 10 | 0.261 / 0.260 / 0.259 |
| sc2ts n300k exact | 4 | 4, 4 | 0.420 / 0.420 / 0.426 |
| sc2ts full, k = 1 | 3 | 3, 3 | 8.77 / 7.76 / 9.23 |

**tsinfer, the chr20p workloads.** tsinfer's parameters are given
unchanged to each model, so the models differ. Best of 2 on one core, with
other work on the other cores:

| workload | queries | time (s): all / tree / conserving | mean traceback | segments | mismatches | paths the same as `all_nodes` |
|---|---|---|---|---|---|---|
| ancestors g84 | 144 | 0.47 / 0.42 / 0.41 | 0.018 / 0.022 / 0.022 | 270 / 270 / 270 | 155 each | 103, 108 |
| ancestors g1000 | 70 | 0.48 / 0.48 / 0.51 | 0.029 / 0.051 / 0.051 | 276 / 276 / 276 | 86 each | 29, 30 |
| ancestors g1483 | 200 | 7.27 / 8.71 / 7.92 | 0.10 / 0.62 / 0.63 | 1293 / 1293 / 1293 | 231 each | 22, 22 |
| ancestors g1484 | 200 | 18.9 / 25.2 / 26.5 | 0.70 / 4.08 / 4.13 | 8311 / 8311 / 8317 | 251 each | 0, 0 |
| ancestors g1485 | 200 | 22.3 / 28.0 / 28.2 | 0.33 / 3.95 / 3.97 | 2184 / 2184 / 2184 | 416 each | 9, 8 |
| samples | 30 | 38.7 / 55.4 / 52.9 | 13.1 / 82.5 / 84.1 | 8005 / 8005 / 8006 | 0 each | 0, 0 |
| samples, genetic map | 30 | 55.5 / 52.6 / 51.5 | 94.3 / 93.4 / 93.0 | 6243 / 7149 / 7803 | 881 / 428 / 290 | 0, 0 |
| samples, genetic map, mu = 1e-8 | 30 | 57.5 / 58.2 / 60.4 | 113 / 112 / 104 | 4112 / 4254 / 5168 | 2927 / 2773 / 2140 | 0, 0 |

With one `r` for every site, the paths of the three models have the same
numbers of segments and mismatches, and different breakpoints: in
`tree_nodes` the cost of a switch into a site has the logarithm of the
number of nodes in its tree in it, so among paths with as many switches
the best one switches where the trees have fewest nodes. A constant `r`
in `all_nodes` is a constant cost of a switch, which Viterbi handles
well; in `tree_nodes` the cost differs at every tree, as it does with a
genetic map, and matching is 20% to 45% slower in the large groups with a
traceback 6 to 12 times larger. With the genetic map the times are the
same, and the models differ as models: a switch is more likely in
`tree_nodes`, by the ratio of the two numbers of nodes, and more likely
again in `conserving` out of a node that ends, where it does not depend
on `r` at all.

**tsinfer, whole inferences.** tsinfer main (with tsls from this branch and the model passed to its
`MatchingManager`) on two subsets of 1000 Genomes chr20: 10 to 12 Mb with
every 8th sample, and 10 to 14 Mb with every 4th, biallelic SNPs with a
known ancestral allele, `r = 0.01` and `mu = 1e-20`, 3 threads. The tree
sequences are the output of `tsinfer match`.

| data | path compression | model | CPU time (s) | mean traceback | nodes | edges | trees | mutations | size (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| 2 Mb, 401 samples | no | `all_nodes` | 47.9 | 0.78 | 12,142 | 76,718 | 11,317 | 23,906 | 5.32 |
| | | `tree_nodes` | 72.1 | 5.17 | 12,142 | 76,718 | 9,779 | 23,906 | 5.32 |
| | | `conserving` | 75.3 | 5.23 | 12,142 | 76,795 | 9,548 | 23,906 | 5.32 |
| 2 Mb, 401 samples | yes | `all_nodes` | 619 | 1.14 | 81,254 | 227,893 | 11,246 | 23,906 | 12.22 |
| | | `tree_nodes` | 721 | 5.76 | 82,544 | 233,809 | 9,697 | 23,906 | 12.46 |
| | | `conserving` | 723 | 5.82 | 82,578 | 233,665 | 9,487 | 23,906 | 12.45 |
| 4 Mb, 801 samples | no | `all_nodes` | 259 | 0.66 | 32,461 | 242,643 | 30,156 | 62,470 | 14.84 |
| | | `tree_nodes` | 430 | 5.84 | 32,461 | 242,643 | 24,782 | 62,470 | 14.84 |
| | | `conserving` | 440 | 5.94 | 32,461 | 242,859 | 24,145 | 62,470 | 14.85 |

- Every site has one mutation in every run, and without path compression
  the edges are as many (`conserving` has 0.1% more). They are not the same
  edges: about 20% of them are shared with `all_nodes`, and 65% to 72% of
  the matched haplotypes have another path.
- `tree_nodes` and `conserving` have 14% to 20% fewer trees, which fits
  breakpoints gathering where the trees have fewest nodes.
- With path compression they have about 2.5% more edges and 2% larger
  files.
- `tsinfer match` takes 50% to 70% more CPU time without path compression,
  and 17% more with it, where the tree sequences are several times larger.
  The traceback is 5 to 9 times larger.

## Final comparison with tsinfer-hmm (October 2026)

The last comparison of tsls (`e4d99c8`) with tsinfer-hmm, before
tsinfer-hmm was removed. It was run with `paired.py` from commit `1d70724`,
with the tsls build installed in place of that commit's: each query is
matched three times with each engine, alternating between them, and the
best time for each engine is kept. One process, pinned to one core of a
4-core VM with 15 GB of RAM (other work ran on the other cores). The
workloads are those of `bench.py`; the times include building the HMM for
each query. Mean times are per query, and the ratio is total tsls time
over total tsinfer-hmm time. Memory is the largest `total_memory` either
engine reported for a query (mostly the Viterbi traceback), not the
process's memory. Paths are classed against tsinfer-hmm's: the same path,
a different path with the same model log likelihood (a tie), or a better
or worse one.

| workload | queries | tsinfer-hmm mean time | tsls mean time | time ratio | tsinfer-hmm memory (MiB) | tsls memory (MiB) | paths same/tie/better/worse |
|---|---|---|---|---|---|---|---|
| ancestors, group 84 | 50 | 4.2 ms | 2.8 ms | 0.703 | 64 | 4 | 49/1/0/0 |
| ancestors, group 1000 | 50 | 11.2 ms | 6.4 ms | 0.572 | 64 | 4 | 48/2/0/0 |
| ancestors, group 1483 | 100 | 49.8 ms | 26.8 ms | 0.539 | 64 | 9 | 100/0/0/0 |
| ancestors, group 1484 | 50 | 123 ms | 58.8 ms | 0.477 | 64 | 10 | 49/1/0/0 |
| ancestors, group 1485 | 100 | 144 ms | 81.8 ms | 0.566 | 64 | 11 | 99/1/0/0 |
| samples, constant r | 6 | 4.4 s | 1.39 s | 0.315 | 128 | 13 | 6/0/0/0 |
| samples, map, mu = 1e-20 | 6 | 14.2 s | 2.28 s | 0.161 | 384 | 53 | 6/0/0/0 |
| samples, map, mu = 1e-8 | 6 | 13 s | 1.98 s | 0.152 | 448 | 53 | 1/5/0/0 |
| sc2ts 100k, k = 1 | 10 | 3.63 s | 19 ms | 0.005 | 640 | 4 | 4/2/3/1 |
| sc2ts 100k, exact | 10 | 6.36 s | 23 ms | 0.004 | 960 | 4 | 8/2/0/0 |
| sc2ts 300k, exact | 4 | 13.5 s | 85 ms | 0.006 | 1792 | 10 | 3/1/0/0 |
| full sc2ts ARG, k = 1 | 3 | 69.1 s | 2.55 s | 0.037 | 2368 | 104 | 3/0/0/0 |

The full sc2ts ARG (3.4M nodes) was run once per query, rather than three
times.

- On the tsinfer workloads, tsls takes 0.48-0.70 of tsinfer-hmm's time on
  ancestors, 0.32 on samples with constant recombination, and 0.15-0.16
  under the HapMap II recombination map, with 6-16 times less memory. The
  paths are tsinfer-hmm's apart from a few ties.
- On the sc2ts sub-ARGs, tsls is 160-280 times faster than tsinfer-hmm
  (19-85 ms against 3.6-13.5 s per query), with 4-10 MiB of memory against
  640-1,792 MiB. On the full ARG it is 27 times faster (2.6 s against
  69 s per query), with 104 MiB against 2.3 GiB. The gain is smaller there
  because the full ARG's trees span fewer sites, so fewer sites can be
  processed sparsely.
- With the k = 1 threshold, neither engine is guaranteed to find the
  optimal path when it costs more than the threshold allows: tsinfer-hmm
  floors the normalised values, so nodes with different numbers of
  mismatches can tie (its path was worse for 3 queries on the 100k
  sub-ARG), and tsls prunes them (its path was worse for 1). sc2ts reruns
  such queries without a threshold. Exact matching gives the same paths
  apart from ties.
