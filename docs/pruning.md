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

(sec_pruning)=

# Pruning the Viterbi algorithm

The Viterbi algorithm keeps a value for every node at every site, although
most nodes are soon far too unlikely to be on the best path. The
`prune_threshold` of {meth}`tsls.Viterbi.run` stops it following them. This
page works through a small example of the kind that
[sc2ts](https://github.com/tskit-dev/sc2ts) matches, to show what the
threshold does and why the result can still be trusted.
{ref}`sec_likelihood_model` has the argument in general.

## The tree

In sc2ts every node of the tree is a sequence, and a new sequence is
matched against all of them. This tree has seven nodes and eleven sites.
Node 0 is the reference sequence, and each branch has one or two mutations,
labelled with their site and new allele:

```{code-cell}
import math

import numpy as np
import tskit

import tsls

tables = tskit.TableCollection(sequence_length=11)
for time in [3, 2, 2, 1, 0, 1, 0]:
    tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE, time=time)
for parent, child in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
    tables.edges.add_row(left=0, right=11, parent=parent, child=child)
for position in range(11):
    tables.sites.add_row(position=position, ancestral_state="A")
mutations = {
    1: [(1, "T"), (4, "G")],
    2: [(2, "C"), (7, "T")],
    3: [(5, "T")],
    4: [(6, "-"), (8, "G")],
    5: [(3, "T")],
    6: [(9, "C")],
}
for node, node_mutations in mutations.items():
    for site, derived_state in node_mutations:
        tables.mutations.add_row(site=site, node=node, derived_state=derived_state)
tables.sort()
ts = tables.tree_sequence()

labels = {m.id: f"{m.site}{m.derived_state}" for m in ts.mutations()}
ts.draw_svg(size=(500, 300), mutation_labels=labels, y_axis=True)
```

The alleles are the four bases and a deletion. These are the sequences of
the nodes:

```{code-cell}
alleles = ["A", "C", "G", "T", "-"]
index = tsls.Index(ts, alleles=alleles)
viterbi = tsls.Viterbi(index)

G = ts.genotype_matrix(alleles=tuple(alleles))
sites = np.arange(ts.num_sites)


def sequence(h):
    return "".join(index.alleles[sites, h])


for node in range(ts.num_nodes):
    print(node, sequence(G[:, node]))
```

## The model

sc2ts chooses its parameters so that a switch between nodes is about as
likely as `k` mismatches. tsls describes both as odds (see
{ref}`sec_likelihood_model`): the mismatch odds `e` of a mismatch rather
than a match at a site, and the switch odds `q` of switching to a given
node rather than staying. We take `k = 3`, and make a switch slightly more
likely than three mismatches:

```{code-cell}
k = 3
mismatch = 0.0125
e = tsls.mismatch_odds(mismatch, len(alleles))
recombination = tsls.recombination_probability(1.1 * e**k, ts.num_nodes)
q = tsls.switch_odds(recombination, ts.num_nodes)
print("Mismatch odds:", e)
print("Switch odds:", q)
print("A switch in mismatches:", np.log(q) / np.log(e))
```

The number of nodes given to these helpers is that of the model of the
{class}`tsls.Viterbi`: `ts.num_nodes` for the default, and
`index.num_tree_nodes` for the others (see {ref}`sec_likelihood_model`).
In this tree every node is in the tree at every site, so the two are the
same, and so are the three models.

So the **cost** of a path is the number of its mismatches, plus `k` for
each switch, and the best path is the one that costs least:

```{code-cell}
def cost(match, h):
    num_mismatches = np.sum(match.matched_haplotype != h)
    num_switches = len(match.parent) - 1
    return int(num_mismatches + k * num_switches)
```

## What Viterbi keeps

Our first sequence is that of node 4, with a new mutation at the last
site:

```{code-cell}
h = G[:, 4].astype(np.int8)
h[10] = alleles.index("G")
print(sequence(h))
```

{meth}`tsls.Viterbi.run_matrix` returns the values that Viterbi keeps as
well as the path, as a `(path, matrix)` tuple. The value of a node at a site is the likelihood of the
best path that ends on that node there, as a fraction of the best node's.
Dividing its logarithm by the logarithm of `e` turns it into the number of
mismatches that the node is behind the best node:

```{code-cell}
def print_behind(matrix):
    V = matrix.decode()
    print("site " + "".join(f"{node:>6}" for node in range(ts.num_nodes)))
    for site, values in enumerate(V):
        row = ""
        for value in values:
            if value < 1e-300:
                row += "     ·"
            else:
                row += f"{np.log(value) / np.log(e) + 0.0:6.1f}"
        print(f"{site:>4} " + row)


exact, exact_matrix = viterbi.run_matrix(h, recombination, mismatch)
print("Copied from node", exact.parent, "at a cost of", cost(exact, h))
print_behind(exact_matrix)
```

Read down the column of a node to follow it along the sequence. Node 4 is
the best node from start to end. Node 1 keeps up until site 6, where node 4
has a mutation that it does not, and is two behind after site 8. Node 2 is
one behind after site 1, two after site 2 and three after site 4.

No node gets further behind than about four. A path can always switch to a
node from the best node, at the cost of a switch, so that a node is never
more than a switch (3.0 here) behind before the site, and one more if it
mismatches there.

Every one of these values is kept and updated, in case the path through
that node turns out to be the best in the end. Here, none of them does.

## Pruning

With a prune threshold, a node whose value falls below the threshold at a
site is dropped: it is given the smallest value there is, in common with
all the other dropped nodes. {func}`tsls.path_threshold` gives the
threshold for a budget of mismatches, which is `e` to the power of the
budget, less a little to allow for rounding. With a budget of one mismatch:

```{code-cell}
threshold = tsls.path_threshold(1, mismatch, len(alleles))
print("Threshold:", threshold)
pruned, pruned_matrix = viterbi.run_matrix(
    h, recombination, mismatch, prune_threshold=threshold
)
print("Copied from node", pruned.parent, "at a cost of", cost(pruned, h))
print_behind(pruned_matrix)
```

A dot is a node that was dropped: every node that was two or more behind.
The path is the same, and Viterbi kept fewer values to find it. (A node
with the same value as its parent in the tree has no value of its own, so
both counts are less than the 77 entries of the table.)

```{code-cell}
print("Values kept, exact:", len(exact_matrix.values))
print("Values kept, pruned:", len(pruned_matrix.values))
```

## Why the result can be trusted

Pruning can lose the best path, if that path goes through a node while the
node is dropped. The budget says when it cannot.

Take a path that costs at most `b` in total. At every site, the part of it
up to that site costs at most `b`, so its last node is at most `b` behind a
path with no mismatches or switches, and so at most `b` behind the best
node. With a budget of `b`, that node is never dropped. So:

- if the best path costs at most `b`, pruning with a budget of `b` finds
  it; and
- if the path that comes back costs at most `b`, it **is** the best path,
  because the best path costs no more than it does.

The second point is a check that needs nothing but the result. Our path
costs 1 and the budget was 1, so we know that it is the best path without
running the exact algorithm. A path that comes back costing more than the
budget might not be the best, and the match has to be run again with a
larger budget.

## A budget with switches

A switch costs `k` mismatches, but its odds are `q`, which is not exactly
`e` to the power of `k`. So the threshold for a cost is the smallest of the
thresholds of each way to spend it: no switches, one switch and `k` fewer
mismatches, and so on. This is how sc2ts sets it:

```{code-cell}
def cost_threshold(max_cost):
    thresholds = []
    num_switches = 0
    while num_switches * k <= max_cost:
        thresholds.append(
            tsls.path_threshold(
                math.floor(max_cost - num_switches * k),
                mismatch,
                len(alleles),
                num_switches=num_switches,
                recombination=recombination,
                num_nodes=ts.num_nodes,
            )
        )
        num_switches += 1
    return min(thresholds)


for max_cost in range(1, 5):
    print(max_cost, cost_threshold(max_cost))
```

## Matching in passes

sc2ts matches in passes, so that a sequence that is a mismatch or two from
one already in the tree is matched with a small budget, and only the
others are matched again. The first pass has a budget of 1, and the second
a budget of 2. A sequence whose match costs more than the budget goes on
to the next pass. The last pass uses the cost of the match from the second
pass as its budget: the best path costs no more than that, so the last
pass always finds it.

```{code-cell}
def report(budget, match, h):
    # The segments of a match are from right to left
    nodes = match.parent[::-1]
    print(f"Budget {budget}: copied from {nodes} at a cost of {cost(match, h)}")


def match_in_passes(h):
    for budget in [1, 2]:
        threshold = cost_threshold(budget)
        match = viterbi.run(h, recombination, mismatch, prune_threshold=threshold)
        report(budget, match, h)
        if cost(match, h) <= budget:
            return match
    budget = cost(match, h)
    threshold = cost_threshold(budget)
    match = viterbi.run(h, recombination, mismatch, prune_threshold=threshold)
    report(budget, match, h)
    return match


match = match_in_passes(h)
```

The first sequence is done in one pass. This one is a recombinant: it is
node 5 up to site 4, and node 4 from site 5:

```{code-cell}
recombinant = np.concatenate([G[:5, 5], G[5:, 4]]).astype(np.int8)
print(sequence(recombinant))
match = match_in_passes(recombinant)
```

With a budget of 1, Viterbi drops node 4 at site 2, where it is two behind
node 5. It also drops every later path that switches to node 4, because a
switch costs more than the budget. The path it returns stays on node 5 and
has three mismatches. That costs more than 1, so the path is not known to
be the best, and here it is not: the path with a switch is slightly more
likely.

The second pass returns the path with the switch, but at a cost of 3 it is
over the budget of 2, so nothing yet says that it is the best. The last
pass has a budget of 3 and returns a path that costs 3, which settles it.

## What pruning saves

Pruning reduces the number of values that Viterbi keeps and updates at
each site, and so the memory for the traceback:
`match.stats.mean_traceback_size` is the mean number kept at a site. On a tree
as small as this one that is of no importance. On a tree of many thousands
of sequences, most nodes are more than a mismatch or two behind the best
node at most sites, and a small budget drops them.

How much time this saves depends on the tree and on the sequences, so
measure it on your own data. Matching in passes keeps the result exact,
whatever the budgets are.
