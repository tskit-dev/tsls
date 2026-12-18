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
{class}`tsls.PathSampler`, {class}`tsls.Forward`, {class}`tsls.Backward`,
{class}`tsls.AlleleProbabilities` and {class}`tsls.Diploid`) and of a
{class}`tsls.ViterbiManager` chooses one. For $u$ at the previous site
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

### Haploid log likelihoods

Use {func}`tsls.log_likelihood` for the log sum of path weights over a
window of sites. For repeated calculations, reuse a {class}`tsls.LogLikelihood`
object. It uses the same log-space recurrence as {class}`tsls.PathSampler`
without drawing a path, storing predecessors or saving a forward matrix.

{meth}`tsls.Forward.run` also provides a log likelihood and can be faster.
Use it when you need the forward matrix. It applies a numerical floor to
zero and very small forward values. {class}`tsls.LogLikelihood` applies
no floor, so impossible paths retain zero weight. If every path has zero
weight, it raises {class}`tsls.MatchImpossible`.

## Diploid copying

For a biallelic site let $g_j$ count copies of allele 1 in an unphased
genotype. The hidden state is an ordered pair of nodes. Each homolog
starts and moves independently according to the same model above.
Both homologs can copy the same node. Given the copied nodes, the
two allele emissions are independent. Observing only their sum can
make the two copying paths dependent.
Thus a matrix $F$ of pair weights becomes $T_j^T F T_j$ on entering
site $j$, including the first site. The reverse operation on a matrix
$B$ of suffix weights is $T_j B T_j^T$.

Write $e_a(u)$ for the haploid emission weight of allele $a$ from node
$u$. Multiply entry $(u,v)$ by $e_a(u)e_a(v)$ for a homozygote $2a$,
and by $e_0(u)e_1(v)+e_1(u)e_0(v)$ for a heterozygote. A missing call
has weight $(1-\mu_j)^2$. Normalise after each observation. The sum
of the logs of the forward normalisation factors is the log likelihood.

To track phase, label the homolog carrying allele 0 at the most recent
heterozygote in the direction of the pass first. At a heterozygote add
the incoming matrix to its transpose before applying $e_0(u)e_1(v)$.
This includes both possible labellings, even at the first heterozygote.
At a cut just after a heterozygote, the entrywise products of prefix
and suffix matrices sum to the weight for the same phase at the next
heterozygote. Transposing the suffix gives the opposite phase weight.
Divide the first by their sum. At a missing site combine both alignments
and sum by the count of copied alleles, without another emission.
Observed genotypes keep their given counts.

(sec_diploid_rank)=

### What rank controls

The `rank` argument to {meth}`tsls.Diploid.run` and {func}`tsls.diploid`
limits how many **pairs of haploid vectors** each of the forward and
backward passes keeps. Each vector can still give weight to every donor
in the tree.

If we knew the phase of every observed heterozygote, we could run the
haploid model separately on the two homologs. For one such phase history
$k$, let $p_k(u)$ and $q_k(v)$ be the normalised weights of copying nodes
$u$ and $v$ on the two homologs. The joint weight matrix for that history
is the outer product $p_k q_k^T$, which has matrix rank one. With unknown
phase we add these products, weighted by the relative support $w_k$ for
each history. For example, the forward matrix at a site is represented as

$$
\widehat F(u,v) = \sum_{k=1}^{K} w_k\,p_k(u)\,q_k(v),
\qquad \sum_{k=1}^{K} w_k = 1.
$$

The matrix has rank at most $K$. Its actual rank can be smaller if the
vectors are linearly dependent. The argument `rank` sets an upper bound
$R$ on $K$. It accepts positive powers of two (1, 2, 4, 8, 16, ...),
with four as the default.

The first observed heterozygote fixes the homolog labels. Each subsequent
one introduces two possibilities for each history. Allele 1 can be on
the same homolog as at the preceding heterozygote or on the other one.
Homozygous and missing calls introduce no new phase choices.

| Observed heterozygotes passed | Unmerged histories | `rank=1` | `rank=2` | `rank=4` | `rank=8` |
|---:|---:|---:|---:|---:|---:|
| 0 or 1 | 1 | 1 | 1 | 1 | 1 |
| 2 | 2 | 1 | 2 | 2 | 2 |
| 3 | 4 | 1 | 2 | 4 | 4 |
| 4 | 8 | 1 | 2 | 4 | 8 |
| 10 | 512 | 1 | 2 | 4 | 8 |

When doubling would exceed the cap, the algorithm merges histories that
differ only in the oldest retained phase choice. A cap of $R=2^b$ keeps
the last $b$ choices explicit in each direction. Rank one therefore
merges at every heterozygote after the first. Each doubling of the cap
retains one more choice. Older observations still affect the weights and
donor vectors. If the entire query contains at most $b+1$ heterozygotes,
neither pass merges any histories and the calculation is exact up to
rounding.

### Storage and computation

A dense matrix needs $n_j^2$ values at site $j$. The factorisation needs
$2K n_j$ vector entries and $K$ weights per direction. For example, with
10,000 donors a dense matrix has 100 million entries. At the cap, rank
four uses 80,000 vector entries and rank eight uses 160,000. Combining
the two passes for a posterior requires comparing every forward component
with every backward component. Doubling the cap can quadruple this work,
from 16 pairs at rank four to 64 at rank eight. Subtree maps and
overlaps also need space quadratic in the number of components.

For a query with $h$ observed heterozygotes, the solver allocates space
for $C=\min(R,2^{\max(0,h-1)})$ components. For example, with three
heterozygotes even `rank=32` needs room for only four components.
The workspace belongs to one run. For concurrent queries, share the
index and give each worker its own solver.

(sec_diploid_checkpoints)=

### Forward checkpoints and memory use

At site $j$ the posterior combines a prefix through $j$ and a suffix
strictly after $j$. Keeping all the prefixes would need $m$ snapshots
for $m$ sites. Instead the solver saves checkpoints, then replays blocks
of the prefix as it works backwards. Each snapshot includes donor IDs,
the two columns per component, component weights and orientation state.
Donor IDs matter because the active list may have a different order when
the same tree is reached from the other direction.

#### Subtree updates

Phased and diploid imputation share one subtree algorithm. Each phased
site can have a different number of alleles. Diploid imputation requires
biallelic sites. Every donor, including a non-leaf, contributes one
row $x$ of width $w=1$ or $w=2C$. A subtree stores its donor count,
sum of rows and a pending map $x\mapsto Ax+b$. The corresponding sum
update is $S\mapsto AS+nb$ for $n$ donors. A virtual root joins the
forest and contributes no row.

At a tree boundary open the ancestor paths of affected edges, pushing
pending maps onto the node's own row and its children. Mark a donor as
discontinuous only if isolated after processing the entire boundary.
Count its lost mass once, even across several departures. At a site open
mutation paths too. Each exposed donor and each unopened child subtree
inherits the closest mutation, or the ancestral allele. These disjoint
parts give allele sums without subtraction. Use the transition to update
each sum, derive the observation multipliers and compose both operations
into one map per allele. The diploid maps combine
the branch weights, orientations and adjacent merges described above.
For missing genotypes in the conserving model, only the transition
changes the donor rows. The common emission contributes to the forward
normalisation factor.

Append a constant one to each row. During smoothing store the sum of
outer products of augmented prefix and suffix rows, **before** the two
pending maps. Applying augmented maps $A$ and $B$ gives $A P B^T$ for
overlap $P$. During replay, save the previous prefix rows and maps on
first modification at each site. Moving backwards, push the current
suffix maps before restoring children. Restore prefix maps from the log
and rebuild exposed overlaps from child summaries. This works even for
zero emissions, complete recombination and singular merges.

For $K$ exposed nodes and adjacent unopened subtrees, dense composition
and overlap work costs at most $O(K w^3)$ per site plus edge traversal.
A star can still require visiting all donors. The first pass measures
how many rows would need saving during replay. It ends a block after
1,024 sites or when the estimated log reaches 512 MiB. A single site's
edits can push the log beyond this threshold. Each checkpoint stores the
active rows, so checkpoint processing is linear in panel size per block.
With $D$ maximum active donors, $B$ blocks, $n$ total nodes and $m$ sites,
the workspace takes $O(n + Dw^2 + DwB + m)$ plus one block's log and
allele-specific maps and overlaps.

Both solvers preserve zero emissions. A zero total weight raises
{class}`tsls.MatchImpossible`. This can differ from the compressed
forward and backward matrices when their numerical floor raises
zero or very small values. Changing summation order can also change
hard phase calls when a link probability is near one half.

### When is a merge accurate?

The approximation assumes that, **given the retained phase choices**,
forgetting an older choice leaves little dependence between the two
current donors. Independence of the two haploid copying processes before
observing the genotypes does not ensure this. An unphased observation can
support two particular donor pairs while ruling out other combinations
of those same donors.

For example, suppose two equally likely histories put all their weight
on pairs $(A,B)$ and $(C,D)$ respectively. After merging, each homolog
still has the same two possible donors with equal probability. But the
merged product gives probability $1/4$ to each of $(A,B)$, $(A,D)$,
$(C,B)$ and $(C,D)$. Half the weight now goes to pairs that neither
history supported.

More generally, let $w_1,w_2$ be the weights of the histories being
merged, with $w=w_1+w_2>0$. The replacement is $w\bar p\bar q^T$, where
$\bar p=(w_1p_1+w_2p_2)/w$ and likewise for $\bar q$. It preserves both
donor marginals exactly at this step. The sum of the absolute changes
over all donor pairs is

$$
\sum_{u,v} \left|
w_1 p_1(u)q_1(v) + w_2 p_2(u)q_2(v) - w\bar p(u)\bar q(v)
\right|
= \frac{w_1 w_2}{w}\,\lVert p_1-p_2\rVert_1\,\lVert q_1-q_2\rVert_1.
$$

Thus a merge changes little if one history has very little weight or
if the histories give similar donor distributions for **either** homolog.
For instance, recombination can erase the influence of an old phase
choice. The approximation is more vulnerable when several histories
remain plausible and imply different donors on **both** homologs. Closely
spaced heterozygotes with little recombination can force a merge while
an older choice still matters.

The algorithm merges by age without checking these conditions. The
formula measures one merge. Later observations can favour a pair whose
weight changed, and repeated merges can affect the likelihood, imputed
genotypes and phase probabilities. There is no general error bound for
these outputs. Comparing results at successive powers of two can reveal
sensitivity to the cap. Agreement alone cannot establish accuracy when
both settings discard older phase information.

## Diploid path draws

For an unphased biallelic query, give counts 0, 1, 2 or missing at each
site. This example assumes a biallelic index and a count vector `g`.

```python
import numpy as np
import tsls

sampler = tsls.DiploidPathSampler(index, model="conserving")
mu = np.where(g == tsls.MISSING_DATA, 0.0, 0.01)
draw = sampler.run(g, recombination, mu, seed=123)
first, second = draw.paths
inherited = first.matched_haplotype + second.matched_haplotype
counts = np.where(g == tsls.MISSING_DATA, inherited, g)
```

The example gives missing observations unit emission. As elsewhere, a
nonzero mismatch rate at a missing site contributes the match factor.
Each row of `draw.haplotypes` contains phased observations with missing
values preserved. A copied allele may disagree with an observation.
A random global swap gives labelled draws. Use relative orientation
to compare phases across draws.

For compatible labelled observations $h,k$, write $L(h)$ for the sum of
haploid path weights. The exact phase distribution assigns probability
$L(h)L(k)/Z$ to this pair, where $Z$ sums the products over all
labellings. Conditional on the phase, draw the paths independently,
including when the observations coincide. The exact result's
`log_likelihood` is $\log Z$. For $H$ observed heterozygotes, the number
of histories after fixing the first label is $2^{\max(0,H-1)}$.
Through four heterozygotes we sample from the unmerged forward mixture.
From five through twelve we enumerate histories with haploid log scores
to avoid quadratic growth of the affine maps. Larger exact requests
raise a ValueError. Use `run_many` to reuse the phase calculation across draws.

### Experimental importance proposals

```python
proposal = sampler.propose(g, recombination, mu, rank=4, seed=123)
```

The default proposal uses the terminal mixture and the branch weights
recorded before each merge. With rank $2^b$ the newest $b$ relative
orientations index the terminal component. At each merge two adjacent
histories differ in their oldest retained link. Store the fraction of
their combined mass coming from the first history, using one half for
a pair of zero mass. Work backwards from the sampled component, drawing
the discarded bit and reconstructing its predecessor index. This costs
one double per component per merge. Each complete phase determines
exactly one terminal component and sequence of discarded bits.

To give all phases support, mix the terminal distribution with 1% uniform
mass and each binary decision with 1% fair-coin mass. The alternative
`method="links"` makes independent link decisions from the smoothed
adjacent probabilities with the same fair-coin mixture. Include the
global labelling probability of one half when $H>0$. The sum of log
choice probabilities is `log_phase_probability`, or $\log q(h,k)$.

Both proposals sample exact paths given the proposed phase. Their
conditional path probabilities cancel, giving the log importance weight

$$
\log L(h) + \log L(k) - \log q(h,k).
$$

An impossible proposed phase has `paths=None` and weight zero. Retain
that zero in the denominator when averaging weights to estimate $Z$.
Use normalised weights to estimate posterior expectations. Check the
effective sample size and variation across seeds, since rare large
weights can dominate on long sequences. A single log importance weight
is not the genotype log likelihood.
