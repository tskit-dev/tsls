(sec_likelihood_model)=

# The likelihood model

Let $n$ be the total number of nodes in the tree sequence. At site $j$ the
available copying states $S_j$ are the nodes with a parent or at least one
child in the local tree, and $n_j=|S_j|$ is their number, which is
`num_tree_nodes` of the {class}`tsls.Index`.

## Copying paths

Let $r_j$ be the recombination probability on entering site $j$, and let
$I_j(u,v)=1$ if $u=v$ and that node is present in every tree between the
two sites, including both endpoint trees. Otherwise it is zero. Returning
to the same node after a gap in its presence requires a recombination.

There are three models, which differ in the nodes that a recombination
chooses among, and in what becomes of a node that leaves the tree. The
`model` of each algorithm's class ({class}`tsls.Viterbi`,
{class}`tsls.PathSampler`, {class}`tsls.Forward`, {class}`tsls.Backward` and
{class}`tsls.AlleleProbabilities`) and of a {class}`tsls.ViterbiManager` chooses one. For $u$ at the previous site
and $v\in S_j$, the transition weight $T_j(u,v)$ is:

| `model` | $u$ in every tree between the sites | otherwise | start |
|---|---|---|---|
| `"all_nodes"` (the default) | $r_j/n + (1-r_j) I_j(u,v)$ | $r_j/n$ | $1/n$ |
| `"tree_nodes"` | $r_j/n_j + (1-r_j) I_j(u,v)$ | $r_j/n_j$ | $1/n_0$ |
| `"conserving"` | $r_j/n_j + (1-r_j) I_j(u,v)$ | $1/n_j$ | $1/n_0$ |

Forward starts with the weight in the last column on each node in $S_0$
and applies the first site's transition.

**`all_nodes`.** A recombination chooses uniformly among all $n$ nodes of
the tree sequence. Probability assigned to the nodes that are not in
$S_j$ is lost, so that $r_j n_j/n$ is the probability of a recombination
onto a node that can be copied. Before the first emission, each node of
$S_0$ has weight $(1-r_0+r_0 n_0/n)/n$. The result at a site depends on
the number of nodes in the whole tree sequence, including those in no
tree at all.

**`tree_nodes`.** A recombination chooses uniformly among the $n_j$ nodes
in the tree at the site, so that $r_j$ is the probability of a
recombination, and the model at a site depends only on the trees around
it. A node that leaves the tree before site $j$ keeps the part $r_j$ of
its probability, and the rest is lost.

**`conserving`.** As `tree_nodes`, except that a node that is not in
every tree between two sites recombines for certain: all of its
probability goes to the nodes of $S_j$, in equal parts. Nothing is lost,
provided that every site has a node to copy ($n_j>0$): each row of $T_j$
then sums to one, so this is a hidden Markov model in the usual sense, and
the likelihoods of all haplotypes sum to one. A site in a tree with no
nodes has nowhere for the probability to go. No haplotype can be copied
across it in any model, and a run over it raises
{class}`tsls.MatchImpossible`.

### How the models are related

Divide a row of $T_j$ by $1-r_j$. What is left depends on the rate and on
the number of nodes only through the ratio $r_j/(N(1-r_j))$, where $N$ is
$n$ or $n_j$. So `all_nodes` with rates $r_j$ and `tree_nodes` with rates
$r'_j$ give every path the same weight, up to a factor that is the same
for all paths, when

$$
\frac{r_j}{n(1-r_j)} = \frac{r'_j}{n_j(1-r'_j)} .
$$

A certain recombination is certain in both: $r'_j=1$ when $r_j=1$. The
Viterbi paths and the copying probabilities are then the same. A row of
$T_j$ in `all_nodes` is that in `tree_nodes` times $1-r_j+r_jn_j/n$,
which is $(1-r_j)/(1-r'_j)$ when $r_j<1$ and $n_j/n$ when $r_j=1$, and
the start is smaller by $n_0/n$. So the log likelihood in `all_nodes` is
that in `tree_nodes` plus
$\sum_j\log(1-r_j+r_jn_j/n) + \log(n_0/n)$. In terms of the helpers
below,

```python
r_tree = tsls.recombination_probability(
    tsls.switch_odds(r_all, ts.num_nodes), index.num_tree_nodes
)
```

With one rate for every site, the two models differ in practice where the
number of nodes in the tree changes: in `tree_nodes` a switch costs less
in a tree with fewer nodes.

`conserving` is not a change of rates. It differs from `tree_nodes` only
where a node leaves the tree, and there a switch out of that node is more
likely by the factor $1/r_j$. Viterbi paths therefore copy a node up to
the end of its span more often. When no node leaves the tree, as in a
tree sequence in which every node of every tree spans the whole sequence,
the two models are the same.

## Alleles and missing observations

At site $j$ with $A_j$ alleles, the copied node emits its own allele with
probability $m_j=1-(A_j-1)\mu_j$ and each other allele with probability
$\mu_j$. Choose probabilities so that $0\le r_j,\mu_j\le1$ and
$(A_j-1)\mu_j\le1$. An explicit allele list sets $A_j$ to its length.
By default tsls counts distinct ancestral and derived states at the site,
with a minimum of two.

For a missing query allele, every node receives the match weight $m_j$.
When positive, this factor cancels from relative path weights and
contributes $\log m_j$ to the log likelihood compared with omitting the
emission at that site.

## Interpreting results

A path's weight is the product of its initial weight at the first site,
its emission weights, and its transitions between sites. The initial
weight of a node of $S_0$ is the value that forward gives it before the
first emission: $(1-r_0+r_0n_0/n)/n$ in `all_nodes`, and $1/n_0$ in the
other models. Viterbi selects a maximum-weight path. The initial weight is
common to all starting nodes and does not affect this choice.

The log likelihood of the matrix of {meth}`tsls.Viterbi.run_matrix` is
the log of the weight of that path. In `conserving` this is the log
probability of copying that path and observing the haplotype. It is never
more than the log likelihood of forward, which sums the weights of all
the paths. For a run over a window of the sites, the first site is the
first of the window.

Two positions of a breakpoint of the path are as likely as each other when
the weights of the two paths are equal. The paths differ in one emission
and one switch, and tsls compares minus the logs of those two terms for
each path. It takes them to be equal when they differ by at most
$10^{-12}$, or by that fraction of the smaller of them if it is more than
one. Weights that should be equal are products of different terms when
the rates differ between the sites, and are then equal only up to
rounding. This is the test behind `left_min` and `left_max` of a
{class}`tsls.Path`.

Forward sums the path weights. Its log likelihood is the sum of the logs
of its per-site normalisation factors. For a fully observed haplotype in
`all_nodes` or `tree_nodes`, this is the log probability of observing the
haplotype **and** surviving through the last site. In `conserving`
nothing is lost, and it is the log probability of the haplotype. Backward
uses the factors from the same forward run. The elementwise product of
the decoded matrices gives the copying probabilities conditional on the
observations and, where it applies, survival.

After the values at a site are normalised, a value below the smallest
positive normal double is set to it, so that no value underflows to zero.
These identities describe the recursions before this flooring, which only
changes values that small.

## Viterbi pruning

Relative to continuous copying, a transition requiring recombination has
weight $q_j=(r_j/N)/(1-r_j+r_j/N)$, where $N$ is $n$ in `all_nodes` and
$n_j$ in the other models. Relative to a match with $m_j>0$, a
mismatch has weight $e_j=\mu_j/m_j$. {func}`tsls.path_threshold` uses
these ratios to choose a prune threshold for a given budget of mismatches
and switches. Count a return after a gap as a switch. {ref}`sec_pruning`
works through an example.

Give {func}`tsls.switch_odds`, {func}`tsls.recombination_probability` and
{func}`tsls.path_threshold` the number of nodes of the model:
`ts.num_nodes` for `all_nodes`, and `index.num_tree_nodes`, which has a
number for each site, for the others. In `conserving`, a switch out of a
node that has left the tree has the weight $(1/n_j)/(1-r_j+r_j/n_j)$,
which is at least $q_j$ and at most one. Count it as a switch: the bound
below then holds as it stands.

When all ratios are at most one, a path's product of ratios can only
decrease as it extends. The product of the $k$ smallest mismatch ratios
and the $s$ smallest switch ratios thus bounds every prefix of a path
with at most $k$ mismatches and $s$ switches from below. Normalising by
the best prefix can only increase that relative weight. If an optimal
path meets the budget, pruning values strictly below this bound preserves
an optimum in exact arithmetic, provided flooring does not alter the
competing path weights. The helper reduces the bound by a relative
tolerance for rounding.

(sec_viterbi_ties)=
## Tied Viterbi nodes

By default, Viterbi returns a deterministic optimal path. Pass an integer
`seed` to {meth}`tsls.Viterbi.run` or {meth}`tsls.Viterbi.run_matrix` to
sample among ties. Let $V_j(u)$ be the best prefix weight ending at copying
node $u$ at site $j$ in the matched window. With pruning enabled, traceback
uses the scores retained by that run.

1. At the last site, draw uniformly from the present nodes with maximum
   $V_j(u)$. This draw also matters for a path with a single segment.
2. Given the chosen node $v$ at site $j$, draw uniformly from the nodes $u$
   present at $j-1$ that maximize $V_{j-1}(u) T_j(u,v)$, using the
   transition weights in the table above.

Every eligible node ID counts once, including internal nodes and leaves
that inherit their score from an ancestor. For example, if a three-node
clade and one node elsewhere all tie, each of the four nodes has
probability $1/4$. If staying and switching tie, the current node counts
once. Copying the same node across a gap in its presence still requires a
switch, with the forced-switch weight in `conserving`.

Traceback tests for exact equality of the computed floating-point log
costs at both the endpoint and each predecessor draw. Mathematically
equal weights reached through different calculations can round to
different costs. Local uniform draws can give complete optimal paths
different probabilities, because the number of tied predecessors can
depend on the endpoint. The breakpoint ranges describe the sampled path.

Each call starts a SplitMix64 generator from the supplied unsigned 64-bit
seed. Rejection sampling gives every eligible node the same chance,
regardless of the order in which traceback visits the candidates.
Repeating a call with the same version, method, inputs, settings and seed
reproduces the path. Changing methods, `sparse_min_sites`, or
`prune_threshold` can change the path for that seed.

### Deterministic tree medoid

Set `tie_break="medoid"` to choose a representative of the same tied
set at each decision. For tied nodes $C$ in the tree at the candidate
site, choose

$$
\arg\min_{u \in C} \sum_{v \in C} d(u,v).
$$

Here $d$ counts edges, joining separate roots through the virtual root
(one additional edge from each root). An equal sum favours the smallest
node ID. The medoid minimises expected tree distance to a uniform draw
from $C$. Its definition uses the topology, including unary nodes.
Renumbering nodes can change the result when several medoids tie.

The rule acts locally during traceback. It preserves the Viterbi
objective and makes no claim to minimise prediction error or the
distance between entire paths. It is mutually exclusive with `seed`.
At the endpoint use the tree at the last site. When choosing a
predecessor of a node at $j$, use the tree at $j-1$, even if the
partition into connected components changes at $j$.

The calculation visits the union of paths from candidates to the
virtual root. Count candidates in each subtree in a bottom-up pass.
Moving from a parent into a subtree with $k$ candidates changes the
sum by $|C|-2k$. A top-down pass therefore gives all the sums relative
to the virtual root in linear time in the size of this union. This adds
one 64-bit scratch value per node during traceback.


(sec_posterior_paths)=
## Posterior path sampling

{meth}`tsls.PathSampler.run` draws each path with probability equal to its
weight divided by the sum of all path weights in the window. This conditions
on the observed haplotype and, in `all_nodes` and `tree_nodes`, on survival
through the window. At the last site it draws a node in proportion to its
forward weight. Given node $v$ at site $j$, the probability of
copying $u$ at the previous site is proportional to $F_{j-1}(u) T_j(u,v)$.
Each node counts separately, including nodes that inherit a forward value.
At a missing site the matched allele is the allele of the drawn node.

All three models use the transition weights in the table above. In
`conserving`, nodes that have left the tree contribute their full forward
weight to recombination, even when the recombination rate is zero.
A recombination onto the same node continues its segment if the node
was present throughout. Copying it again across a gap starts a new segment.

The returned log likelihood is the log of the sum of the path weights.
Sampling uses log weights and preserves exact zeros. A very unlikely
prefix can recover when later observations favour it, and a window of
zero total weight raises {class}`tsls.MatchImpossible`. The log likelihood
from {meth}`tsls.Forward.run` can differ when its numerical floor
raises zero or very small forward values.

### Interpreting switches in a draw

When all $n$ nodes are present in every tree and have the same emission
weight at each site, the expected number of parent changes is
$\sum_{j=1}^{m-1} r_j(1-1/n)$ over $m$ sites. A recombination redraws
the current node with probability $1/n$. Informative observations or
changes in the available nodes can change that expectation.

The sc2ts Viterbi calibration fixes the switch odds $q$ for each
destination. The corresponding total recombination probability
$r=qn/(1-q+qn)$ increases with panel size. On the sc2ts 100k sub-ARG,
$q$ was about $2.41\times10^{-6}$ and $r$ was 0.21 per site. For three
queries with single-segment Viterbi paths, posterior draws had about
6,270 segments over 29,565 sites, yet differed from the Viterbi haplotype
at only one to three sites. Many parents explain the local alleles equally
well. With these rates, a switch in one draw provides little evidence for
a particular recombination breakpoint. {func}`tsls.switch_odds` and
{func}`tsls.recombination_probability` convert between the two rate scales.

### Cost of a draw

One forward pass records a potential recombination predecessor at each
site and carries the site of the last sampled recombination with each
forward value. On recombination the predecessor distribution is the same
for every destination, so one draw serves all destinations at that site.
Traceback follows those links from the sampled endpoint. The links take
eight bytes per site in the window. Each call repeats the forward pass.

To choose an individual node within a group of equal forward values, the
sampler descends the tree, scanning child lists along one path. It can do
this at each site even if traceback uses few of the sampled predecessors.
On a star tree the scan can visit a number of children proportional to the
number of leaves at each site. Large polytomies can therefore make a draw
substantially more expensive than computing the forward matrix.
