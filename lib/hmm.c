/*
 * The Li and Stephens HMM on a tree sequence.
 *
 * The states of the HMM at a given position are all the nodes in the tree
 * at that position, that is, the nodes with a parent or at least one child.
 * Likelihoods are stored on a subset of the nodes: a node with
 * NULL_LIKELIHOOD has the same likelihood as its nearest ancestor with a
 * value. After processing each site we remove the value from any node
 * whose value equals the value it would inherit from its parent. Every root
 * always has a value.
 *
 * The tree at a position and the values of its nodes are a tsls_state_t,
 * which knows nothing of the algorithms or of the likelihood model. Each
 * algorithm is a struct that has a state and the memory that only it
 * needs, with a loop over the sites that moves the state's tree to each
 * site and then processes the site:
 *
 * - tsls_viterbi_t finds a most likely copying path. Its values are costs,
 *   minus the logs of the likelihoods, and it records each change to them
 *   for its traceback.
 * - tsls_forward_t and tsls_backward_t compute the forward and backward
 *   matrices.
 * - tsls_path_sampler_t draws a path from its posterior distribution, in a
 *   forward pass and a traceback.
 * - tsls_allele_probabilities_t computes the posterior probability of each
 *   allele at each site. It keeps a value for every node of its tree, and
 *   shares nothing with the others but the index.
 *
 * What an algorithm needs of the tree updates is in the arguments that it
 * passes them (see tsls_state_update_tree).
 *
 * The models are described in docs/likelihood_model.md. At each site we
 * recombine with probability rho, and then copy a node chosen uniformly
 * from n nodes; otherwise we stay on the same node. In the all_nodes model
 * n is the number of nodes of the tree sequence (the path ends if the node
 * isn't in the tree), and in the others it is the number in the tree at
 * the site (tsls_model_num_nodes). So the value of a node becomes
 * p * (1 - rho + rho / n) or rho / n (Viterbi), or p * (1 - rho) + rho / n * S
 * (forward and backward, where S is the total over all states at the
 * previous site). The forward algorithm starts from a uniform distribution
 * over the n nodes. Values are normalised at each site (by the maximum for
 * Viterbi and the sum for forward). In Viterbi, values below prune_threshold
 * are then set to DBL_MIN; in all the algorithms, values below DBL_MIN are
 * set to it, so that no value underflows to zero.
 *
 * A site is processed in one of two ways. Dense processing visits every
 * node with a value, and is what the forward and backward algorithms and
 * the path sampler always do. Sparse processing, in Viterbi only, visits just
 * the nodes that mismatch at the site, which it finds from a numbering of
 * the tree: a tree is numbered if it has at least sparse_min_sites sites,
 * and a site of a numbered tree is sparse when it can be and dense
 * otherwise (see tsls_viterbi_process_site_sparse).
 *
 * When a node enters the tree it gets the value 0, and so it can only be
 * reached by recombination. When a node leaves the tree, the probability
 * of continuing from it is only the probability of recombination. So a node
 * can only be copied from one site to the next without recombination if it
 * is in the tree over the whole interval between them.
 *
 * The conserving model differs in the node that leaves: it recombines for
 * certain, so that all of its value goes on, in equal parts, to the nodes
 * in the tree at the next site, and nothing is lost. The values of the
 * nodes that have left since the last site are therefore kept until the
 * next: their sum in the forward algorithm (left_total), and the best of
 * them in Viterbi (left_cost, see tsls_viterbi_site_ceiling). The backward
 * algorithm goes the other way, so there it is the nodes that enter the
 * tree that are given a value (see tsls_backward_process_site).
 */

#if defined(__linux__)
/* For posix_memalign and madvise */
#define _DEFAULT_SOURCE
#endif

#include "tsls.h"

#include <assert.h>
#include <float.h>
#include <stdio.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

/* For the innermost helpers, which GCC doesn't always inline, and for the
 * functions that every algorithm calls with constant arguments of its own
 * (the tree updates, tsls_state_coalesce_likelihoods), which inlining
 * specialises. */
#if defined(__GNUC__)
#define ALWAYS_INLINE inline __attribute__((always_inline))
#define NOINLINE      __attribute__((noinline))
#elif defined(_MSC_VER)
#define ALWAYS_INLINE __forceinline
#define NOINLINE      __declspec(noinline)
#else
#define ALWAYS_INLINE inline
#define NOINLINE
#endif

/* The number of trailing zero bits of x, which must be nonzero */
static inline int
count_trailing_zeros(uint64_t x)
{
#if defined(_MSC_VER)
    unsigned long index;
    _BitScanForward64(&index, x);
    return (int) index;
#else
    return __builtin_ctzll(x);
#endif
}

/* Allocate an array that is accessed at random, such as the per-node arrays
 * walked up the tree. On Linux, large arrays are mapped directly, aligned
 * to 2 MiB, and backed by transparent huge pages where available
 * (MADV_HUGEPAGE), which greatly reduces TLB misses in the walks. They are
 * mapped directly because memory from malloc may already have been touched
 * with small pages, which madvise doesn't change. Free with tsls_large_free,
 * with the same size. */
#define HUGE_PAGE_SIZE ((size_t) 2 * 1024 * 1024)

static inline bool
tsls_large_alloc_uses_mmap(size_t size)
{
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    return size >= HUGE_PAGE_SIZE / 2;
#else
    (void) size;
    return false;
#endif
}

static void *
tsls_large_alloc(size_t size)
{
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    size_t rounded, head, tail;
    char *p, *aligned;

    if (tsls_large_alloc_uses_mmap(size)) {
        rounded = (size + HUGE_PAGE_SIZE - 1) & ~(HUGE_PAGE_SIZE - 1);
        p = mmap(NULL, rounded + HUGE_PAGE_SIZE, PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            return NULL;
        }
        /* Trim the mapping to a range aligned to the huge page size */
        aligned = (char *) (((uintptr_t) p + HUGE_PAGE_SIZE - 1)
                            & ~((uintptr_t) HUGE_PAGE_SIZE - 1));
        head = (size_t) (aligned - p);
        tail = HUGE_PAGE_SIZE - head;
        if (head > 0) {
            (void) munmap(p, head);
        }
        /* head < HUGE_PAGE_SIZE, so there is always a tail */
        (void) munmap(aligned + rounded, tail);
        /* Huge pages are only advice, so failure doesn't matter */
        (void) madvise(aligned, rounded, MADV_HUGEPAGE);
        return aligned;
    }
#endif
    return malloc(size);
}

static void
tsls_large_free(void *p, size_t size)
{
    if (p == NULL) {
        return;
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (tsls_large_alloc_uses_mmap(size)) {
        (void) munmap(p, (size + HUGE_PAGE_SIZE - 1) & ~(HUGE_PAGE_SIZE - 1));
        return;
    }
#endif
    free(p);
}

/* Free an array of N + 1 elements allocated with tsls_large_alloc */
#define tsls_large_free_array(array, n)                                                 \
    do {                                                                                \
        tsls_large_free(array, ((n) + 1) * sizeof(*(array)));                           \
        array = NULL;                                                                   \
    } while (0)

/* SplitMix64 (Sebastiano Vigna, https://prng.di.unimi.it/splitmix64.c).
 * Each traceback has its own 64-bit state, initialised from the caller's seed. */
static inline uint64_t
tsls_mix64(uint64_t x)
{
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static inline uint64_t
tsls_random_next(uint64_t *state)
{
    return tsls_mix64(*state += UINT64_C(0x9e3779b97f4a7c15));
}

static inline uint64_t
tsls_random_below(uint64_t *state, uint64_t bound)
{
    /* Reject the first 2^64 % bound words so each remainder occurs equally often. */
    const uint64_t threshold = -bound % bound;
    uint64_t x;
    do {
        x = tsls_random_next(state);
    } while (x < threshold);
    return x % bound;
}

enum {
    TSLS_STREAM_LEFT = 1,
    TSLS_STREAM_STAY,
    TSLS_STREAM_END,
    TSLS_STREAM_RECOMBINE,
    TSLS_STREAM_FROM_LEFT
};

static inline double
tsls_draw_uniform(uint64_t seed, tsk_id_t site, uint64_t stream, tsk_id_t item)
{
    const uint64_t key = ((uint64_t) site << 32) | stream;
    const uint64_t x = tsls_mix64(tsls_mix64(seed ^ tsls_mix64(key)) ^ (uint64_t) item);
    /* The last midpoint rounds to 1 in binary64. */
    return TSK_MIN(((double) (x >> 11) + 0.5) * 0x1p-53, 0x1.fffffffffffffp-1);
}

/* The tree is kept as parent links and numbers of children: the walks only
 * go up the tree, and a node is in the tree if it has a parent or a child. */
static inline void
remove_edge(
    tsk_id_t p, tsk_id_t c, tsls_node_t *restrict tree, int32_t *restrict num_children)
{
    tree[c].parent = NULL_NODE;
    num_children[p]--;
}

static inline void
insert_edge(
    tsk_id_t p, tsk_id_t c, tsls_node_t *restrict tree, int32_t *restrict num_children)
{
    tree[c].parent = p;
    num_children[p]++;
}

/* During the forward and backward sweeps, the allelic state of every node
 * without a parent is ROOT_ALLELE, unless it has a mutation at the current
 * site. insert_edge and remove_edge keep this up to date. */
#define ROOT_ALLELE (-2)

/* Returns the allelic state of node u, given a tree in which the nodes with
 * mutations at the current site have their allelic states set and the roots
 * are marked with ROOT_ALLELE, so the walk up the tree doesn't need to
 * check for the root. Every node on the path from u is also given the state
 * found, so that later walks through the path stop there, and recorded in
 * touched so that clear_touched_allelic_state can unset them. Looking up
 * the states of many nodes then costs the size of the union of their paths
 * up to a mutation or root, rather than the sum of the path lengths. Only
 * nodes without a state are written, so the touched nodes are never roots
 * or mutation nodes, and each is touched at most once. This is the
 * innermost loop of the HMM, so there is deliberately no assert here (the
 * Python module is compiled with asserts on); the marks are checked in
 * tsls_state_check. */
static ALWAYS_INLINE tsls_allele_t
get_memoised_allelic_state(tsls_node_t *restrict tree, tsk_id_t u,
    tsls_allele_t ancestral_state, tsk_id_t *restrict touched, int *num_touched)
{
    tsls_allele_t state;
    tsk_id_t v = u;
    int n = *num_touched;

    while (tree[v].allelic_state == TSK_NULL) {
        v = tree[v].parent;
    }
    state = tree[v].allelic_state;
    while (u != v) {
        tree[u].allelic_state = state;
        touched[n] = u;
        n++;
        u = tree[u].parent;
    }
    *num_touched = n;
    return likely(state != ROOT_ALLELE) ? state : ancestral_state;
}

static inline void
clear_touched_allelic_state(
    tsls_node_t *restrict tree, const tsk_id_t *restrict touched, int num_touched)
{
    int j;

    for (j = 0; j < num_touched; j++) {
        tree[touched[j]].allelic_state = TSK_NULL;
    }
}

/* Position the specified null tree position at the tree containing x,
 * seeking from whichever end of the sequence is closer, as
 * tsk_tree_seek_from_null does. The edges of the tree are then the edges
 * in the tp->in range (stepping by tp->direction) that cover x. */
static int WARN_UNUSED
seek_tree_position(tsk_tree_position_t *tp, double x)
{
    int ret = 0;
    const tsk_treeseq_t *ts = tp->tree_sequence;
    const double *restrict breakpoints = ts->breakpoints;
    const tsk_size_t num_trees = ts->num_trees;
    tsk_id_t index;

    assert(tp->index == -1);
    assert(0 <= x && x < ts->tables->sequence_length);
    index = (tsk_id_t) tsk_search_sorted(breakpoints, num_trees + 1, x);
    if (breakpoints[index] > x) {
        index--;
    }
    if (x <= ts->tables->sequence_length / 2) {
        ret = tsk_tree_position_seek_forward(tp, index);
    } else {
        ret = tsk_tree_position_seek_backward(tp, index);
    }
    return ret;
}

/*===================================================================
 * Compressed matrix
 *===================================================================
 */

int
tsls_compressed_matrix_alloc(
    tsls_compressed_matrix_t *self, size_t num_sites, size_t block_size)
{
    int ret = 0;

    memset(self, 0, sizeof(*self));
    self->num_sites = num_sites;
    self->normalisation_factor = calloc(num_sites + 1, sizeof(double));
    self->num_values = calloc(num_sites + 1, sizeof(tsk_size_t));
    self->nodes = calloc(num_sites + 1, sizeof(tsk_id_t *));
    self->values = calloc(num_sites + 1, sizeof(double *));
    self->flags = calloc(num_sites + 1, sizeof(int8_t *));
    if (self->normalisation_factor == NULL || self->num_values == NULL
        || self->nodes == NULL || self->values == NULL || self->flags == NULL) {
        ret = TSLS_ERR_NO_MEMORY;
        goto out;
    }
    if (tsls_blockalloc_init(&self->allocator, TSK_MAX(block_size, 1024)) != 0) {
        ret = TSLS_ERR_NO_MEMORY;
        goto out;
    }
out:
    return ret;
}

int
tsls_compressed_matrix_free(tsls_compressed_matrix_t *self)
{
    tsls_safe_free(self->normalisation_factor);
    tsls_safe_free(self->num_values);
    tsls_safe_free(self->nodes);
    tsls_safe_free(self->values);
    tsls_safe_free(self->flags);
    tsls_blockalloc_free(&self->allocator);
    return 0;
}

size_t
tsls_compressed_matrix_get_total_values(const tsls_compressed_matrix_t *self)
{
    size_t j;
    size_t total = 0;

    for (j = 0; j < self->num_sites; j++) {
        total += self->num_values[j];
    }
    return total;
}

/* Round up to a multiple of 8 bytes so that the doubles stay aligned. */
static inline size_t
aligned_size(size_t size)
{
    return (size + 7) & ~((size_t) 7);
}

/* Store the likelihoods of the specified nodes at this site, for the
 * forward and backward algorithms (which have no flags). */
static int WARN_UNUSED
tsls_compressed_matrix_store_site(tsls_compressed_matrix_t *self, tsk_id_t site,
    double normalisation_factor, int num_values, const tsk_id_t *restrict nodes,
    const tsls_likelihood_t *restrict L)
{
    int ret = 0;
    int j;
    tsk_id_t *restrict nodes_out;
    double *restrict values_out;

    values_out = tsls_blockalloc_get(
        &self->allocator, aligned_size((size_t) num_values * sizeof(double)));
    nodes_out = tsls_blockalloc_get(
        &self->allocator, aligned_size((size_t) num_values * sizeof(tsk_id_t)));
    if (values_out == NULL || nodes_out == NULL) {
        ret = TSLS_ERR_NO_MEMORY;
        goto out;
    }
    for (j = 0; j < num_values; j++) {
        nodes_out[j] = nodes[j];
        values_out[j] = L[nodes[j]].value;
    }
    self->normalisation_factor[site] = normalisation_factor;
    self->num_values[site] = (tsk_size_t) num_values;
    self->nodes[site] = nodes_out;
    self->values[site] = values_out;
    self->flags[site] = NULL;
out:
    return ret;
}

/* Store the normalised Viterbi values of the specified nodes at this site,
 * exp(-(cost - best_cost)), and their recombination_required flags. */
static int WARN_UNUSED
tsls_compressed_matrix_store_costs(tsls_compressed_matrix_t *self, tsk_id_t site,
    double normalisation_factor, int num_values, const tsk_id_t *restrict nodes,
    const tsls_likelihood_t *restrict L, const tsls_node_t *restrict tree,
    double best_cost)
{
    int ret = 0;
    int j;
    tsk_id_t *restrict nodes_out;
    double *restrict values_out;
    int8_t *restrict flags_out;

    flags_out = tsls_blockalloc_get(
        &self->allocator, aligned_size((size_t) num_values * sizeof(int8_t)));
    values_out = tsls_blockalloc_get(
        &self->allocator, aligned_size((size_t) num_values * sizeof(double)));
    nodes_out = tsls_blockalloc_get(
        &self->allocator, aligned_size((size_t) num_values * sizeof(tsk_id_t)));
    if (flags_out == NULL || values_out == NULL || nodes_out == NULL) {
        ret = TSLS_ERR_NO_MEMORY;
        goto out;
    }
    for (j = 0; j < num_values; j++) {
        nodes_out[j] = nodes[j];
        values_out[j] = exp(-(L[nodes[j]].current - best_cost));
        flags_out[j] = tree[nodes[j]].recombination_required;
    }
    self->normalisation_factor[site] = normalisation_factor;
    self->num_values[site] = (tsk_size_t) num_values;
    self->nodes[site] = nodes_out;
    self->values[site] = values_out;
    self->flags[site] = flags_out;
out:
    return ret;
}

/*===================================================================
 * Index
 *===================================================================
 */

/* Returns the index of the specified state in the list of alleles, or -1
 * if it is not in the list. */
static int
find_allele(const char *state, tsk_size_t length, const char **alleles,
    const tsk_size_t *allele_length, tsk_size_t num_alleles)
{
    tsk_size_t j;

    for (j = 0; j < num_alleles; j++) {
        if (allele_length[j] == length && memcmp(alleles[j], state, length) == 0) {
            return (int) j;
        }
    }
    return -1;
}

/* Returns the code for the specified state. If the state is not in the list
 * of alleles and add is true, it is appended to the list. */
static int
encode_allele(const char *state, tsk_size_t length, const char **alleles,
    tsk_size_t *allele_length, tsk_size_t *num_alleles, bool add)
{
    int ret = find_allele(state, length, alleles, allele_length, *num_alleles);

    if (ret < 0) {
        if (!add) {
            ret = TSLS_ERR_UNKNOWN_ALLELE;
        } else if (*num_alleles == TSLS_MAX_ALLELES) {
            ret = TSLS_ERR_TOO_MANY_ALLELES;
        } else {
            alleles[*num_alleles] = state;
            allele_length[*num_alleles] = length;
            ret = (int) *num_alleles;
            (*num_alleles)++;
        }
    }
    return ret;
}

/* Set up the specified list of n alleles for a site, storing the lengths of
 * the alleles in allele_length. */
static int WARN_UNUSED
init_site_alleles(const char **alleles, tsk_size_t n, tsk_size_t *allele_length)
{
    int ret = 0;
    tsk_size_t k;

    if (n > TSLS_MAX_ALLELES) {
        ret = TSLS_ERR_TOO_MANY_ALLELES;
        goto out;
    }
    for (k = 0; k < n; k++) {
        allele_length[k] = (tsk_size_t) strlen(alleles[k]);
        if (find_allele(alleles[k], allele_length[k], alleles, allele_length, k) >= 0) {
            ret = TSLS_ERR_DUPLICATE_ALLELE;
            goto out;
        }
    }
out:
    return ret;
}

/* Encode the ancestral and derived states of the tree sequence as integers.
 * If alleles is NULL, the alleles are numbered at each site as in tskit's
 * genotype decoding: the ancestral state is 0, and the derived states are
 * numbered in order of their first appearance at the site, with at least
 * two alleles at each site. Otherwise, alleles is the concatenation of a
 * list of alleles for each site, with num_site_alleles[j] alleles for site
 * j, and each state is its index in its site's list. The number of alleles
 * at a site is then the length of its list. */
static int WARN_UNUSED
tsls_index_encode_alleles(
    tsls_index_t *self, const char **alleles, const tsk_size_t *num_site_alleles)
{
    int ret = 0;
    const tsk_treeseq_t *ts = self->tree_sequence;
    const tsk_site_table_t *sites = &ts->tables->sites;
    const bool given = alleles != NULL;
    const char *site_alleles[TSLS_MAX_ALLELES];
    tsk_size_t allele_length[TSLS_MAX_ALLELES];
    const char **list = site_alleles;
    const tsk_mutation_t *mutation;
    tsk_size_t j, k, n, offset;
    tsk_size_t mutation_offset = 0;
    tsk_size_t alleles_offset = 0;
    int code;

    for (j = 0; j < self->num_sites; j++) {
        /* Mutations are sorted by site, so the mutations of each site are
         * contiguous in the mutation table */
        self->site_mutations_offset[j] = mutation_offset;
        mutation_offset += ts->site_mutations_length[j];
        n = 0;
        if (given) {
            list = alleles + alleles_offset;
            n = num_site_alleles[j];
            alleles_offset += n;
            ret = init_site_alleles(list, n, allele_length);
            if (ret != 0) {
                goto out;
            }
        }
        offset = sites->ancestral_state_offset[j];
        code = encode_allele(sites->ancestral_state + offset,
            sites->ancestral_state_offset[j + 1] - offset, list, allele_length, &n,
            !given);
        if (code < 0) {
            ret = code;
            goto out;
        }
        self->ancestral_state[j] = (tsls_allele_t) code;
        for (k = 0; k < ts->site_mutations_length[j]; k++) {
            mutation = &ts->site_mutations[j][k];
            code = encode_allele(mutation->derived_state, mutation->derived_state_length,
                list, allele_length, &n, !given);
            if (code < 0) {
                ret = code;
                goto out;
            }
            assert(mutation->id == (tsk_id_t) (self->site_mutations_offset[j] + k));
            self->mutation_node[mutation->id] = mutation->node;
            self->mutation_parent[mutation->id] = mutation->parent;
            self->mutation_derived_state[mutation->id] = (tsls_allele_t) code;
        }
        /* With the numbering from the tree sequence, a site always has at
         * least two alleles, so that a haplotype can differ from a site with
         * no mutations (such as a tsinfer ancestor's focal sites, which are
         * not yet in the tree sequence). */
        self->num_alleles[j] = given ? n : TSK_MAX(n, 2);
    }
    self->site_mutations_offset[self->num_sites] = mutation_offset;
out:
    return ret;
}

/* Copy the edges in tskit's insertion and removal orders, so that the
 * tree position's ranges can be read sequentially. */
static void
tsls_index_copy_edges(tsls_index_t *self)
{
    const tsk_table_collection_t *tables = self->tree_sequence->tables;
    const tsk_id_t *restrict insertion_order = tables->indexes.edge_insertion_order;
    const tsk_id_t *restrict removal_order = tables->indexes.edge_removal_order;
    const tsk_id_t *restrict edge_parent = tables->edges.parent;
    const tsk_id_t *restrict edge_child = tables->edges.child;
    const double *restrict edge_left = tables->edges.left;
    const double *restrict edge_right = tables->edges.right;
    tsls_edge_t *restrict insertion_edges = self->insertion_edges;
    tsls_edge_t *restrict removal_edges = self->removal_edges;
    size_t j;
    tsk_id_t e;

    for (j = 0; j < self->num_edges; j++) {
        e = insertion_order[j];
        insertion_edges[j].parent = edge_parent[e];
        insertion_edges[j].child = edge_child[e];
        insertion_edges[j].coordinate = edge_right[e];
        e = removal_order[j];
        removal_edges[j].parent = edge_parent[e];
        removal_edges[j].child = edge_child[e];
        removal_edges[j].coordinate = edge_left[e];
    }
}

/* Return the copied edges for the specified order (one of the ranges of a
 * tree position). */
static inline const tsls_edge_t *
tsls_index_get_edges(const tsls_index_t *self, const tsk_id_t *order)
{
    return order == self->tree_sequence->tables->indexes.edge_insertion_order
               ? self->insertion_edges
               : self->removal_edges;
}

/* Count the nodes in the tree at each site: those on at least one edge
 * there. */
static int WARN_UNUSED
tsls_index_count_tree_nodes(tsls_index_t *self)
{
    int ret = 0;
    const double *restrict position = self->sites_position;
    const tsls_edge_t *restrict edges;
    /* The number of edges of the current tree that each node is on */
    int32_t *restrict num_edges = calloc(self->num_nodes + 1, sizeof(*num_edges));
    tsk_tree_position_t tp;
    tsk_size_t num_tree_nodes = 0;
    tsk_size_t site = 0;
    tsk_id_t nodes[2];
    tsk_id_t j;
    int k;

    tsk_tree_position_init(&tp, self->tree_sequence, 0);
    if (num_edges == NULL) {
        ret = TSLS_ERR_NO_MEMORY;
        goto out;
    }
    while (tsk_tree_position_next(&tp)) {
        edges = tsls_index_get_edges(self, tp.out.order);
        for (j = tp.out.start; j != tp.out.stop; j += tp.direction) {
            nodes[0] = edges[j].parent;
            nodes[1] = edges[j].child;
            for (k = 0; k < 2; k++) {
                num_edges[nodes[k]]--;
                if (num_edges[nodes[k]] == 0) {
                    num_tree_nodes--;
                }
            }
        }
        edges = tsls_index_get_edges(self, tp.in.order);
        for (j = tp.in.start; j != tp.in.stop; j += tp.direction) {
            nodes[0] = edges[j].parent;
            nodes[1] = edges[j].child;
            for (k = 0; k < 2; k++) {
                if (num_edges[nodes[k]] == 0) {
                    num_tree_nodes++;
                }
                num_edges[nodes[k]]++;
            }
        }
        while (site < self->num_sites && position[site] < tp.interval.right) {
            self->num_tree_nodes[site] = num_tree_nodes;
            site++;
        }
    }
    assert(site == self->num_sites);
out:
    tsk_tree_position_free(&tp);
    tsls_safe_free(num_edges);
    return ret;
}

/* Returns true if the specified edge in the in range of a tree position
 * just seeked from null (see seek_tree_position) covers x. Edges in the
 * range all have left <= x in insertion order (a forward seek) and right > x
 * in removal order (a backward seek), so one coordinate is enough. */
static inline bool
seek_edge_covers(const tsk_tree_position_t *tp, const tsls_edge_t *edge, double x)
{
    return tp->direction == TSK_DIR_FORWARD ? edge->coordinate > x
                                            : edge->coordinate <= x;
}

int
tsls_index_init(tsls_index_t *self, const tsk_treeseq_t *tree_sequence,
    const char **alleles, const tsk_size_t *num_site_alleles)
{
    int ret = 0;
    const size_t num_mutations = tsk_treeseq_get_num_mutations(tree_sequence);

    memset(self, 0, sizeof(*self));
    self->tree_sequence = tree_sequence;
    self->num_nodes = tsk_treeseq_get_num_nodes(tree_sequence);
    self->num_sites = tsk_treeseq_get_num_sites(tree_sequence);
    self->num_edges = tsk_treeseq_get_num_edges(tree_sequence);
    self->sites_position = tree_sequence->tables->sites.position;
    self->sequence_length = tsk_treeseq_get_sequence_length(tree_sequence);
    self->num_alleles = malloc((self->num_sites + 1) * sizeof(*self->num_alleles));
    self->ancestral_state
        = malloc((self->num_sites + 1) * sizeof(*self->ancestral_state));
    self->num_tree_nodes = malloc((self->num_sites + 1) * sizeof(*self->num_tree_nodes));
    self->site_mutations_offset
        = malloc((self->num_sites + 1) * sizeof(*self->site_mutations_offset));
    self->mutation_node = malloc((num_mutations + 1) * sizeof(*self->mutation_node));
    self->mutation_parent = malloc((num_mutations + 1) * sizeof(*self->mutation_parent));
    self->mutation_derived_state
        = malloc((num_mutations + 1) * sizeof(*self->mutation_derived_state));
    self->insertion_edges
        = tsls_large_alloc((self->num_edges + 1) * sizeof(*self->insertion_edges));
    self->removal_edges
        = tsls_large_alloc((self->num_edges + 1) * sizeof(*self->removal_edges));
    if (self->num_alleles == NULL || self->ancestral_state == NULL
        || self->num_tree_nodes == NULL || self->site_mutations_offset == NULL
        || self->mutation_node == NULL || self->mutation_parent == NULL
        || self->mutation_derived_state == NULL || self->insertion_edges == NULL
        || self->removal_edges == NULL) {
        ret = TSLS_ERR_NO_MEMORY;
        goto out;
    }
    ret = tsls_index_encode_alleles(self, alleles, num_site_alleles);
    if (ret != 0) {
        goto out;
    }
    tsls_index_copy_edges(self);
    ret = tsls_index_count_tree_nodes(self);
out:
    return ret;
}

int
tsls_index_free(tsls_index_t *self)
{
    tsls_safe_free(self->num_alleles);
    tsls_safe_free(self->ancestral_state);
    tsls_safe_free(self->num_tree_nodes);
    tsls_safe_free(self->site_mutations_offset);
    tsls_safe_free(self->mutation_node);
    tsls_safe_free(self->mutation_parent);
    tsls_safe_free(self->mutation_derived_state);
    tsls_large_free_array(self->insertion_edges, self->num_edges);
    tsls_large_free_array(self->removal_edges, self->num_edges);
    return 0;
}

/*===================================================================
 * Likelihood models and the inputs of a run
 *===================================================================
 */

/* Returns whether model is one of the likelihood models. */
static inline bool
tsls_model_is_valid(int model)
{
    return model == TSLS_MODEL_ALL_NODES || model == TSLS_MODEL_TREE_NODES
           || model == TSLS_MODEL_CONSERVING;
}

/* Returns whether a node that is not in every tree between two sites must
 * recombine in the specified model: all of its probability goes to the
 * nodes in the tree at the second site, and not just the recombining part
 * of it, so that none is lost. */
static inline bool
tsls_model_is_conserving(int model)
{
    return model == TSLS_MODEL_CONSERVING;
}

/* Returns the number of nodes that a recombination chooses among at a site
 * in the specified model. A site with no nodes in its tree has no states,
 * so the number is not used there, and is 1 so that nothing is divided by
 * zero. */
static inline double
tsls_model_num_nodes(const tsls_index_t *index, int model, tsk_id_t site)
{
    if (model == TSLS_MODEL_ALL_NODES) {
        return (double) index->num_nodes;
    }
    return (double) TSK_MAX(index->num_tree_nodes[site], 1);
}

/* Returns -log(p), or infinity if p <= 0. */
static inline double
neg_log(double p)
{
    return p > 0 ? -log(p) : INFINITY;
}

/* Returns -log(1 + x), or infinity if x <= -1. */
static inline double
neg_log1p(double x)
{
    return x > -1 ? -log1p(x) : INFINITY;
}

/* Minus log(exp(-a) + exp(-b)), including zero weights (infinite costs). */
static inline double
tsls_sum_cost(double a, double b)
{
    double best = TSK_MIN(a, b);
    return isinf(best) ? best : best - log1p(exp(best - TSK_MAX(a, b)));
}

static inline double
emission_probability(
    tsls_allele_t node_state, tsls_allele_t state, double mu, double num_alleles)
{
    if (state == TSLS_MISSING_DATA || node_state == state) {
        return 1 - (num_alleles - 1) * mu;
    }
    return mu;
}

static inline int
check_site_allele(const tsls_index_t *index, tsk_id_t site, tsls_allele_t state)
{
    const tsk_size_t num_alleles = index->num_alleles[site];

    if (state < TSLS_MISSING_DATA || (state >= 0 && (tsk_size_t) state >= num_alleles)) {
        return TSLS_ERR_BAD_HAPLOTYPE_ALLELE;
    }
    return 0;
}

/* Check the alleles of the haplotype at the sites [start, end). */
static int WARN_UNUSED
check_haplotype(const tsls_index_t *index, const tsls_allele_t *haplotype,
    tsk_id_t start, tsk_id_t end)
{
    int ret = 0;
    tsk_id_t site;

    for (site = start; site < end; site++) {
        ret = check_site_allele(index, site, haplotype[site]);
        if (ret != 0) {
            goto out;
        }
    }
out:
    return ret;
}

/* Check that the recombination and mismatch probabilities at the sites
 * [start, end) are probabilities, and that the emission probabilities are. */
static int WARN_UNUSED
check_probabilities(const tsls_index_t *index, const double *recombination_probability,
    const double *mismatch_probability, tsk_id_t start, tsk_id_t end)
{
    int ret = 0;
    tsk_id_t j;
    double rho, mu;

    for (j = start; j < end; j++) {
        rho = recombination_probability[j];
        mu = mismatch_probability[j];
        if (!(rho >= 0 && rho <= 1 && mu >= 0 && mu <= 1
                && ((double) index->num_alleles[j] - 1) * mu <= 1)) {
            ret = TSLS_ERR_BAD_PARAM_VALUE;
            goto out;
        }
    }
out:
    return ret;
}

/*===================================================================
 * State: the tree at a position and the values of its nodes
 *===================================================================
 */

/* Each algorithm goes through the sites in its own loop, which moves the
 * tree to each site with tsls_state_update_tree and then runs its function
 * for the site. What an algorithm needs of the tree updates is in the
 * arguments that it passes them: the value of a node that enters the tree,
 * and whether to record the changes, keep the numbers of nodes below each
 * node, or keep the child lists. */

static inline bool
tsls_state_in_tree(const tsls_state_t *self, tsk_id_t u)
{
    return self->tree[u].parent != NULL_NODE || self->num_children[u] > 0;
}

/* Check the tree and the values of its nodes, which every algorithm
 * keeps in the same way. */
static void
tsls_state_check(const tsls_state_t *self)
{
    int num_likelihoods = 0;
    int j;
    tsk_id_t u, v, a;

    for (j = 0; j < self->num_likelihood_nodes; j++) {
        u = self->likelihood_nodes[j];
        assert(self->likelihood[u].value >= 0);
    }
    for (u = 0; u < (tsk_id_t) self->num_nodes; u++) {
        if (self->likelihood[u].value >= 0) {
            num_likelihoods++;
        }
        if (tsls_state_in_tree(self, u)) {
            assert(self->likelihood[u].value != NOT_IN_TREE);
            if (self->tree[u].parent == NULL_NODE) {
                /* Roots always have a likelihood */
                assert(self->likelihood[u].value >= 0);
            }
        } else {
            assert(self->likelihood[u].value == NOT_IN_TREE);
        }
        assert(self->tree[u].allelic_state
               == (self->tree[u].parent == NULL_NODE ? ROOT_ALLELE : TSK_NULL));
        /* Nodes with likelihoods are marked as listed for the walks */
        assert((self->tree[u].cache_stamp == TSLS_LISTED_STAMP)
               == (self->likelihood[u].value >= 0));
        assert(self->tree[u].cache_stamp == TSLS_LISTED_STAMP
               || self->tree[u].cache_stamp <= self->cache_stamp);
        if (self->likelihood[u].value < 0 && tsls_state_in_tree(self, u)
            && self->tree[u].cache_stamp == self->cache_stamp) {
            /* A cached walk leads to the nearest ancestor with a
             * likelihood, and every node between them has a cached walk
             * too, so that giving one of them a likelihood clears the
             * caches (see tsls_state_mark_listed) */
            v = self->tree[u].parent;
            while (self->likelihood[v].value < 0) {
                assert(self->tree[v].cache_stamp == self->cache_stamp);
                v = self->tree[v].parent;
            }
            /* The nodes that the walk passes through on its way there,
             * which have lost their likelihoods since it was cached, have
             * cached walks themselves (see tsls_state_mark_unlisted) */
            a = self->tree[u].listed_ancestor;
            while (self->tree[a].cache_stamp != TSLS_LISTED_STAMP) {
                assert(self->tree[a].cache_stamp == self->cache_stamp);
                a = self->tree[a].listed_ancestor;
            }
            assert(a == v);
        }
    }
    assert(num_likelihoods == self->num_likelihood_nodes);
    (void) num_likelihoods;
}

/* Print the tree and the values of its nodes. */
static void
tsls_state_print(const tsls_state_t *self, FILE *out)
{
    int j;
    tsk_id_t u;

    fprintf(out, "site\tposition\tnum_alleles\tancestral\n");
    for (j = 0; j < (int) self->index->num_sites; j++) {
        fprintf(out, "%d\t%f\t%d\t%d\n", j, self->index->sites_position[j],
            (int) self->index->num_alleles[j], (int) self->index->ancestral_state[j]);
    }
    fprintf(out, "tree = \n");
    fprintf(out, "id\tparent\tnum_children\tlikelihood\n");
    for (j = 0; j < (int) self->num_nodes; j++) {
        fprintf(out, "%d\t%d\t%d\t%f\n", (int) j, self->tree[j].parent,
            self->num_children[j], self->likelihood[j].value);
    }
    fprintf(out, "likelihood nodes\n");
    for (j = 0; j < self->num_likelihood_nodes; j++) {
        u = self->likelihood_nodes[j];
        fprintf(out, "\t%d -> %f\n", u, self->likelihood[u].value);
    }
}

/* Allocate the state for the specified index, which is borrowed. The
 * memory must be zeroed, so that tsls_state_free can be called whether or
 * not this succeeds. */
/* Borrow the probabilities of a run, from when it starts until it ends
 * (see tsls_state_t). */
static inline void
tsls_state_set_probabilities(tsls_state_t *self, const double *recombination_probability,
    const double *mismatch_probability)
{
    self->recombination_probability = recombination_probability;
    self->mismatch_probability = mismatch_probability;
}

static inline void
tsls_state_clear_probabilities(tsls_state_t *self)
{
    self->recombination_probability = NULL;
    self->mismatch_probability = NULL;
}

static int WARN_UNUSED
tsls_state_alloc(tsls_state_t *self, const tsls_index_t *index, int model, int flags)
{
    int ret = 0;
    const size_t N = index->num_nodes;

    if (!tsls_model_is_valid(model)) {
        ret = TSLS_ERR_BAD_PARAM_VALUE;
        goto out;
    }
    self->model = model;
    self->flags = flags;
    self->index = index;
    self->num_nodes = N;
    self->tree = tsls_large_alloc((N + 1) * sizeof(*self->tree));
    self->likelihood = tsls_large_alloc((N + 1) * sizeof(*self->likelihood));
    self->num_children = tsls_large_alloc((N + 1) * sizeof(*self->num_children));
    self->likelihood_nodes = tsls_large_alloc((N + 1) * sizeof(*self->likelihood_nodes));
    self->likelihood_nodes_tmp
        = tsls_large_alloc((N + 1) * sizeof(*self->likelihood_nodes_tmp));
    if (self->tree == NULL || self->likelihood == NULL || self->num_children == NULL
        || self->likelihood_nodes == NULL || self->likelihood_nodes_tmp == NULL) {
        ret = TSLS_ERR_NO_MEMORY;
        goto out;
    }
    self->cache_stamp = 1;
out:
    return ret;
}

static void
tsls_state_free(tsls_state_t *self)
{
    tsls_large_free_array(self->tree, self->num_nodes);
    tsls_large_free_array(self->likelihood, self->num_nodes);
    tsls_large_free_array(self->num_children, self->num_nodes);
    tsls_large_free_array(self->likelihood_nodes, self->num_nodes);
    tsls_large_free_array(self->likelihood_nodes_tmp, self->num_nodes);
}

/* Clear all the walk caches (see tsls_node_t). The caches stay valid as
 * long as no node on a cached path gets a likelihood or a new parent, so
 * this is only needed when one does (see tsls_state_mark_listed and
 * tsls_state_remove_edge). Walks stop at listed nodes whatever their stamp,
 * (they have the largest stamp), so a new stamp is enough. */
static void
tsls_state_clear_walk_caches(tsls_state_t *self)
{
    tsls_node_t *restrict tree = self->tree;
    size_t k;

    self->cache_stamp++;
    if (unlikely(self->cache_stamp == TSLS_LISTED_STAMP)) {
        for (k = 0; k < self->num_nodes; k++) {
            if (tree[k].cache_stamp != TSLS_LISTED_STAMP) {
                tree[k].cache_stamp = 0;
            }
        }
        self->cache_stamp = 1;
    }
}

/* Mark u, which is being given a likelihood, as listed for the walk
 * caches. If u has a cached walk, walks from below may have passed through
 * it to an ancestor that is no longer the nearest, so the caches are
 * cleared first. The caller must not have walked from u itself since it
 * last changed. */
static inline void
tsls_state_mark_listed(tsls_state_t *self, tsk_id_t u)
{
    tsls_node_t *restrict tree = self->tree;

    if (unlikely(tree[u].cache_stamp == self->cache_stamp)) {
        tsls_state_clear_walk_caches(self);
    }
    tree[u].cache_stamp = TSLS_LISTED_STAMP;
    tree[u].listed_ancestor = u;
}

/* Mark u, which has just lost its likelihood, as a node without one whose
 * nearest ancestor with a likelihood is ancestor (via listed_ancestor):
 * walks that reach it continue there. */
static inline void
tsls_state_mark_unlisted(tsls_state_t *self, tsk_id_t u, tsk_id_t ancestor)
{
    self->tree[u].listed_ancestor = ancestor;
    self->tree[u].cache_stamp = self->cache_stamp;
}

static inline void
tsls_state_add_likelihood(tsls_state_t *self, tsk_id_t u, double value)
{
    tsls_state_mark_listed(self, u);
    self->likelihood[u].value = value;
    self->likelihood_nodes[self->num_likelihood_nodes] = u;
    self->num_likelihood_nodes++;
}

/* Record u's Viterbi state before it changes, at most once in each part of
 * the site's traceback delta (see tsls_traceback_delta_t): whether it is listed,
 * its cost and the site of its last change. */
static inline void
tsls_recorder_record_state(
    tsls_recorder_t *self, tsk_id_t u, bool listed, double cost, int32_t site)
{
    tsls_traceback_entry_t *entry;

    if (self->stamp[u] != self->current_stamp) {
        self->stamp[u] = self->current_stamp;
        entry = &self->entries[self->size];
        self->size++;
        entry->node = (uint32_t) u | (listed ? TSLS_DELTA_LISTED : 0);
        entry->site = site;
        entry->cost = cost;
    }
}

/* Record u's current state before it changes, if there is a recorder: only
 * Viterbi has one. */
static ALWAYS_INLINE void
tsls_state_record(const tsls_state_t *self, tsls_recorder_t *recorder, tsk_id_t u)
{
    const tsls_likelihood_t *L = &self->likelihood[u];

    if (recorder != NULL) {
        tsls_recorder_record_state(recorder, u, L->value >= 0, L->value, L->site);
    }
}

/* Start a new part of the traceback delta being recorded: each node is
 * recorded at most once per part. */
static inline void
tsls_recorder_next_stamp(tsls_recorder_t *self)
{
    if (self->current_stamp == UINT32_MAX) {
        memset(self->stamp, 0, (self->num_nodes + 1) * sizeof(*self->stamp));
        self->current_stamp = 0;
    }
    self->current_stamp++;
}

/* Remove the nodes whose likelihood is NOT_IN_TREE from the list of nodes
 * with likelihoods. */
static void
tsls_state_compact_likelihood_nodes(tsls_state_t *self)
{
    tsls_likelihood_t *restrict L = self->likelihood;
    int j, k;
    tsk_id_t *restrict L_nodes = self->likelihood_nodes;

    k = 0;
    for (j = 0; j < self->num_likelihood_nodes; j++) {
        L_nodes[k] = L_nodes[j];
        if (L[L_nodes[j]].value != NOT_IN_TREE) {
            k++;
        }
    }
    self->num_likelihood_nodes = k;
}

/* Take the values from the nodes that have left the tree, which
 * tsls_state_update_tree returned the number of. We mark the nodes and then
 * remove them from the likelihood list in one pass, rather than one pass
 * for each node. */
static ALWAYS_INLINE void
tsls_state_remove_left_nodes(tsls_state_t *self, int num_left, tsls_recorder_t *recorder)
{
    tsls_likelihood_t *restrict L = self->likelihood;
    const tsk_id_t *restrict left = self->likelihood_nodes_tmp;
    tsk_id_t u;
    int k;

    for (k = 0; k < num_left; k++) {
        u = left[k];
        /* An isolated node has no descendants, so no walk ends here */
        tsls_state_record(self, recorder, u);
        L[u].value = NOT_IN_TREE;
        self->tree[u].cache_stamp = 0;
    }
    if (num_left > 0) {
        tsls_state_compact_likelihood_nodes(self);
    }
}

static inline void
tsls_state_update_num_below(
    const tsls_state_t *self, int32_t *restrict num_below, tsk_id_t u, int32_t delta)
{
    const tsls_node_t *restrict tree = self->tree;

    for (; u != NULL_NODE; u = tree[u].parent) {
        num_below[u] += delta;
    }
}

/* Returns the nearest ancestor of u (or u itself) with a likelihood. The
 * answer is cached on the nodes without likelihoods on the path (see
 * tsls_node_t), so that later walks through them stop there; the caches
 * stay valid across sites until a node on a cached path gets a likelihood
 * or a new parent. A walk stops at a node with the current stamp, which is
 * either a node with a likelihood (its own listed_ancestor) or a cached
 * node, whose listed_ancestor may be a node that has since lost its
 * likelihood, and so is followed until a node with a likelihood. This is
 * the innermost loop of the HMM, so it has no asserts (every root has a
 * likelihood, which tsls_state_check checks). */
static ALWAYS_INLINE tsk_id_t
tsls_state_find_listed(tsls_state_t *self, tsk_id_t u)
{
    tsls_node_t *restrict tree = self->tree;
    const uint32_t stamp = self->cache_stamp;
    tsk_id_t v, a;

    v = u;
    while (tree[v].cache_stamp < stamp) {
        v = tree[v].parent;
    }
    a = tree[v].listed_ancestor;
    while (unlikely(tree[a].cache_stamp != TSLS_LISTED_STAMP)) {
        a = tree[a].listed_ancestor;
    }
    v = u;
    while (tree[v].cache_stamp < stamp) {
        tree[v].listed_ancestor = a;
        tree[v].cache_stamp = stamp;
        v = tree[v].parent;
    }
    return a;
}

/* Both kinds of seeded path draws visit children (see tsls_children_t).
 * Make every list empty. */
static void
tsls_children_clear(tsls_children_t *self, size_t num_nodes)
{
    memset(self->first, 0xff, num_nodes * sizeof(*self->first));
}

static inline void
tsls_children_link(tsls_children_t *self, tsk_id_t parent, tsk_id_t child)
{
    tsk_id_t *next = self->next;
    tsk_id_t *prev = self->prev;
    tsk_id_t first = self->first[parent];
    next[child] = first;
    prev[child] = NULL_NODE;
    if (first != NULL_NODE) {
        prev[first] = child;
    }
    self->first[parent] = child;
}

static inline void
tsls_children_unlink(tsls_children_t *self, tsk_id_t parent, tsk_id_t child)
{
    tsk_id_t *next = self->next;
    tsk_id_t *prev = self->prev;
    if (prev[child] == NULL_NODE) {
        self->first[parent] = next[child];
    } else {
        next[prev[child]] = next[child];
    }
    if (next[child] != NULL_NODE) {
        prev[next[child]] = prev[child];
    }
}

/* Remove the edge from p to c from the tree, making sure that the child
 * keeps its likelihood. Nodes that are isolated after removing the edge are
 * added to the isolated list; they only leave the tree if they are still
 * isolated after all the edges at this position have been inserted (see
 * tsls_state_update_tree). */
static ALWAYS_INLINE void
tsls_state_remove_edge(tsls_state_t *self, tsk_id_t p, tsk_id_t c,
    tsk_id_t *restrict isolated, int *num_isolated, tsls_recorder_t *recorder,
    int32_t *num_below, tsls_children_t *children)
{
    tsls_likelihood_t *restrict L = self->likelihood;
    tsk_id_t a;

    if (num_below != NULL) {
        tsls_state_update_num_below(self, num_below, p, -num_below[c]);
    }
    if (L[c].value == NULL_LIKELIHOOD) {
        /* c keeps the value (and in Viterbi the state) it inherited */
        a = tsls_state_find_listed(self, p);
        tsls_state_record(self, recorder, c);
        tsls_state_add_likelihood(self, c, L[a].value);
        L[c].site = L[a].site;
        L[c].current = L[a].current;
    }
    if (children != NULL) {
        tsls_children_unlink(children, p, c);
    }
    remove_edge(p, c, self->tree, self->num_children);
    /* c is now a root, and so has a likelihood, which walks over the
     * cache use in preference to any cached value */
    self->tree[c].allelic_state = ROOT_ALLELE;
    /* Each node can only become isolated once when removing edges, so the
     * isolated list has at most num_nodes entries. */
    if (!tsls_state_in_tree(self, c)) {
        isolated[*num_isolated] = c;
        (*num_isolated)++;
    }
    if (!tsls_state_in_tree(self, p)) {
        /* p was a root, and so has a likelihood */
        assert(L[p].value >= 0);
        isolated[*num_isolated] = p;
        (*num_isolated)++;
    }
}

/* Insert the edge from p to c into the tree. A node that enters the tree
 * is given the specified value: likelihood 0 (in Viterbi, infinite cost, as
 * of the last site), so that it can only be reached by recombination. In
 * the backward algorithm of the conserving model the nodes that enter are
 * those that can only recombine, and get the value that the transition
 * leaves as it is (see tsls_backward_process_site). If entering is
 * NULL the likelihoods are left alone, as when the first tree is built. The
 * values that change are recorded if there is a recorder, the numbers of
 * nodes below each node are kept up to date if num_below is not NULL, and
 * so are the child lists if children is not NULL. */
static ALWAYS_INLINE void
tsls_state_insert_edge(tsls_state_t *self, tsk_id_t p, tsk_id_t c,
    const tsls_likelihood_t *entering, tsls_recorder_t *recorder, int32_t *num_below,
    tsls_children_t *children)
{
    tsls_likelihood_t *restrict L = self->likelihood;

    if (entering != NULL) {
        if (L[p].value == NOT_IN_TREE) {
            tsls_state_record(self, recorder, p);
            tsls_state_add_likelihood(self, p, entering->value);
            L[p].site = entering->site;
            L[p].current = entering->current;
        }
        if (L[c].value == NOT_IN_TREE) {
            tsls_state_record(self, recorder, c);
            tsls_state_add_likelihood(self, c, entering->value);
            L[c].site = entering->site;
            L[c].current = entering->current;
        }
        /* Otherwise the child was a root and keeps its likelihood */
        assert(L[c].value >= 0);
    }
    if (children != NULL) {
        tsls_children_link(children, p, c);
    }
    insert_edge(p, c, self->tree, self->num_children);
    self->tree[c].allelic_state = TSK_NULL;
    if (num_below != NULL) {
        tsls_state_update_num_below(self, num_below, p, num_below[c]);
    }
}

/* Apply the edge removals and insertions recorded in the tree position,
 * which has just moved to the next tree in its direction of travel. The
 * nodes that enter the tree are given the specified value.
 *
 * Returns the number of nodes that have left the tree. They are the first
 * entries of likelihood_nodes_tmp, in the order that they became isolated,
 * and still have their values: the caller reads what its algorithm needs of
 * them, and then calls tsls_state_remove_left_nodes. */
static ALWAYS_INLINE int
tsls_state_update_tree(tsls_state_t *self, const tsk_tree_position_t *tp,
    const tsls_likelihood_t *entering, tsls_recorder_t *recorder, int32_t *num_below,
    tsls_children_t *children)
{
    const tsls_edge_t *restrict out = tsls_index_get_edges(self->index, tp->out.order);
    const tsls_edge_t *restrict in = tsls_index_get_edges(self->index, tp->in.order);
    const int direction = tp->direction;
    tsk_id_t *restrict isolated = self->likelihood_nodes_tmp;
    tsk_id_t j, u;
    int k, num_left, num_isolated = 0;

    for (j = tp->out.start; j != tp->out.stop; j += direction) {
        tsls_state_remove_edge(self, out[j].parent, out[j].child, isolated,
            &num_isolated, recorder, num_below, children);
    }
    for (j = tp->in.start; j != tp->in.stop; j += direction) {
        tsls_state_insert_edge(
            self, in[j].parent, in[j].child, entering, recorder, num_below, children);
    }
    /* Nodes that are still isolated have left the tree. Nodes that were
     * isolated and then inserted again keep their likelihoods. */
    num_left = 0;
    for (k = 0; k < num_isolated; k++) {
        u = isolated[k];
        if (!tsls_state_in_tree(self, u)) {
            isolated[num_left] = u;
            num_left++;
        }
    }
    return num_left;
}

/* Add the likelihoods of the nodes that have left the tree (see
 * tsls_state_update_tree) to the total, which is what the forward
 * algorithm keeps of them in the conserving model. */
static inline void
tsls_state_sum_left_nodes(const tsls_state_t *self, int num_left, double *total)
{
    const tsls_likelihood_t *restrict L = self->likelihood;
    const tsk_id_t *restrict left = self->likelihood_nodes_tmp;
    int k;

    for (k = 0; k < num_left; k++) {
        *total += L[left[k]].value;
    }
}

/* Make every node a root with no cached walk. In Viterbi, every value is as
 * of the specified site, the one before the first of the run. The values
 * themselves are set once the tree is built. */
static void
tsls_state_reset_nodes(tsls_node_t *restrict tree, tsls_likelihood_t *restrict L,
    const size_t num_nodes, const int32_t site)
{
    /* The whole record is written, which is one store. The ancestor of
     * the cached walk is never read while the stamp is 0. */
    const tsls_node_t root = {
        .parent = NULL_NODE,
        .allelic_state = ROOT_ALLELE,
        .recombination_required = -1,
        .unused = 0,
        .traceback_flag = -1,
        .cache_stamp = 0,
        .listed_ancestor = NULL_NODE,
    };
    size_t k;

    for (k = 0; k < num_nodes; k++) {
        tree[k] = root;
        L[k].site = site;
    }
}

/* Reset the state and build the tree containing the specified position,
 * giving each root the specified value. The tree position must be null.
 * If num_below is not NULL it is set to the number of nodes below each
 * node, and if children is not NULL, to the child lists of the tree.
 *
 * This runs once in a run, and its loops over the nodes and the edges are
 * compiled worse inside the loop over the sites (3% more instructions in a
 * tsinfer ancestor match), so it is kept out of its callers. */
static NOINLINE int WARN_UNUSED
tsls_state_init(tsls_state_t *self, tsk_tree_position_t *tp, double position,
    const tsls_likelihood_t *root, int32_t *num_below, tsls_children_t *children)
{
    int ret = 0;
    const size_t N = self->num_nodes;
    const tsls_edge_t *restrict in;
    tsk_id_t u, j;
    size_t k;

    if (children != NULL) {
        tsls_children_clear(children, N);
    }
    memset(self->num_children, 0, N * sizeof(*self->num_children));
    /* Every node's cache stamp is now stale, whatever the state's stamp is */
    tsls_state_reset_nodes(self->tree, self->likelihood, N, root->site);
    if (num_below != NULL) {
        for (k = 0; k < N; k++) {
            num_below[k] = 1;
        }
    }
    ret = seek_tree_position(tp, position);
    if (ret != 0) {
        goto out;
    }
    in = tsls_index_get_edges(self->index, tp->in.order);
    for (j = tp->in.start; j != tp->in.stop; j += tp->direction) {
        /* Most of the edges passed in a long seek have ended already */
        if (unlikely(seek_edge_covers(tp, &in[j], position))) {
            tsls_state_insert_edge(
                self, in[j].parent, in[j].child, NULL, NULL, num_below, children);
        }
    }
    self->num_likelihood_nodes = 0;
    for (u = 0; u < (tsk_id_t) N; u++) {
        if (self->tree[u].parent != NULL_NODE) {
            self->likelihood[u].value = NULL_LIKELIHOOD;
        } else if (self->num_children[u] > 0) {
            tsls_state_add_likelihood(self, u, root->value);
            self->likelihood[u].current = root->current;
        } else {
            self->likelihood[u].value = NOT_IN_TREE;
        }
    }
out:
    return ret;
}

static inline void
tsls_state_set_allelic_state(tsls_state_t *self, const tsk_id_t site)
{
    const tsls_index_t *index = self->index;
    const tsk_id_t *restrict node = index->mutation_node;
    const tsls_allele_t *restrict derived_state = index->mutation_derived_state;
    const tsk_size_t stop = index->site_mutations_offset[site + 1];
    tsk_size_t j;

    for (j = index->site_mutations_offset[site]; j < stop; j++) {
        self->tree[node[j]].allelic_state = derived_state[j];
    }
}

/* Unset the allelic states set for the site's mutations, keeping the
 * roots marked with ROOT_ALLELE (during the sweeps). */
static inline void
tsls_state_unset_allelic_state(tsls_state_t *self, const tsk_id_t site)
{
    const tsls_index_t *index = self->index;
    const tsk_id_t *restrict node = index->mutation_node;
    const tsk_size_t stop = index->site_mutations_offset[site + 1];
    tsk_size_t j;
    tsk_id_t u;

    for (j = index->site_mutations_offset[site]; j < stop; j++) {
        u = node[j];
        self->tree[u].allelic_state
            = self->tree[u].parent == NULL_NODE ? ROOT_ALLELE : TSK_NULL;
    }
}

/* As tsls_state_unset_allelic_state, for the traceback, which doesn't mark
 * the roots. */
static inline void
tsls_state_clear_allelic_state(tsls_state_t *self, const tsk_id_t site)
{
    const tsls_index_t *index = self->index;
    const tsk_id_t *restrict node = index->mutation_node;
    const tsk_size_t stop = index->site_mutations_offset[site + 1];
    tsk_size_t j;

    for (j = index->site_mutations_offset[site]; j < stop; j++) {
        self->tree[node[j]].allelic_state = TSK_NULL;
    }
}

/* Make sure that every node with a mutation at this site that is in the
 * tree has its own likelihood. */
static void
tsls_state_insert_mutation_likelihoods(tsls_state_t *self, const tsk_id_t site)
{
    tsls_likelihood_t *restrict L = self->likelihood;
    tsls_node_t *restrict tree = self->tree;
    const tsls_index_t *index = self->index;
    const tsk_size_t stop = index->site_mutations_offset[site + 1];
    tsk_size_t j;
    tsk_id_t u, node;

    for (j = index->site_mutations_offset[site]; j < stop; j++) {
        node = index->mutation_node[j];
        if (L[node].value == NULL_LIKELIHOOD) {
            /* Walk from the parent, so that the node's own cache (if any)
             * is seen when it's marked (see tsls_state_mark_listed) */
            u = tsls_state_find_listed(self, tree[node].parent);
            tsls_state_add_likelihood(self, node, L[u].value);
            L[node].site = L[u].site;
        }
    }
}

/* Remove likelihoods that are equal to the likelihood inherited from the
 * parent (in the forward and backward algorithms). If match_sites, the
 * site of the value has to be the same too, as when sampling a path, in
 * which it is part of the value. */
static ALWAYS_INLINE void
tsls_state_coalesce_likelihoods(tsls_state_t *self, const bool match_sites)
{
    tsls_likelihood_t *restrict L = self->likelihood;
    tsls_node_t *restrict tree = self->tree;
    tsk_id_t u, p, a;
    const int old_num_likelihood_nodes = self->num_likelihood_nodes;
    tsk_id_t *restrict L_nodes = self->likelihood_nodes;
    int j, num_likelihood_nodes;

    num_likelihood_nodes = 0;
    for (j = 0; j < old_num_likelihood_nodes; j++) {
        u = L_nodes[j];
        p = tree[u].parent;
        if (p != NULL_NODE) {
            /* A removed node had the inherited value, so walks through it
             * to its own ancestor give the same answer. */
            a = tsls_state_find_listed(self, p);
            if (L[u].value == L[a].value && (!match_sites || L[u].site == L[a].site)) {
                L[u].value = NULL_LIKELIHOOD;
                tsls_state_mark_unlisted(self, u, a);
            }
        }
        if (L[u].value >= 0) {
            L_nodes[num_likelihood_nodes] = L_nodes[j];
            num_likelihood_nodes++;
        }
    }
    self->num_likelihood_nodes = num_likelihood_nodes;
}

/* Compute the number of nodes in the tree that inherit the likelihood of
 * each likelihood node. If stamp is not NULL, the number is computed for
 * the nodes without a likelihood that have one below them too, which are
 * stamped with the site (see tsls_path_sampler_draw_node). */
static ALWAYS_INLINE void
tsls_state_compute_num_inheriting(tsls_state_t *self, const int32_t *restrict num_below,
    int32_t *restrict num_inheriting, tsk_id_t *restrict stamp, const tsk_id_t site)
{
    tsls_likelihood_t *restrict L = self->likelihood;
    tsls_node_t *restrict tree = self->tree;
    const tsk_id_t *restrict L_nodes = self->likelihood_nodes;
    tsk_id_t u, w;
    int j;

    for (j = 0; j < self->num_likelihood_nodes; j++) {
        u = L_nodes[j];
        num_inheriting[u] = num_below[u];
    }
    for (j = 0; j < self->num_likelihood_nodes; j++) {
        u = L_nodes[j];
        w = tree[u].parent;
        if (w != NULL_NODE) {
            while (L[w].value == NULL_LIKELIHOOD) {
                /* A posterior draw also needs the count below each child.
                 * Untouched subtrees inherit throughout. Stamp only ancestors
                 * whose counts differ from num_below at this site. */
                if (stamp != NULL) {
                    if (stamp[w] != site) {
                        stamp[w] = site;
                        num_inheriting[w] = num_below[w];
                    }
                    num_inheriting[w] -= num_below[u];
                }
                w = tree[w].parent;
            }
            num_inheriting[w] -= num_below[u];
        }
    }
}

/* Returns the sum of the likelihoods over all the nodes in the tree. */
static double
tsls_state_total_likelihood(
    const tsls_state_t *self, const int32_t *restrict num_inheriting)
{
    tsls_likelihood_t *restrict L = self->likelihood;
    const tsk_id_t *restrict L_nodes = self->likelihood_nodes;
    double total = 0;
    tsk_id_t u;
    int j;

    for (j = 0; j < self->num_likelihood_nodes; j++) {
        u = L_nodes[j];
        assert(num_inheriting[u] > 0);
        total += (double) num_inheriting[u] * L[u].value;
    }
    return total;
}

/* A count of nodes is at most the number of nodes of the tree sequence, and
 * is kept in 32 bits, as the ids of the nodes are. */
typedef char tsls_node_ids_are_32_bit[sizeof(tsk_id_t) == sizeof(int32_t) ? 1 : -1];

/* The arrays of counts that the sums over the nodes of a tree use. */
static int WARN_UNUSED
tsls_counts_alloc(int32_t **num_below, int32_t **num_inheriting, size_t num_nodes)
{
    *num_below = tsls_large_alloc((num_nodes + 1) * sizeof(**num_below));
    *num_inheriting = tsls_large_alloc((num_nodes + 1) * sizeof(**num_inheriting));
    return *num_below == NULL || *num_inheriting == NULL ? TSLS_ERR_NO_MEMORY : 0;
}

/* Returns whether u is in the traceback's tree, in which the parent of a
 * root is the virtual root. */
static inline bool
tsls_state_traceback_in_tree(const tsls_state_t *self, tsk_id_t u)
{
    return self->tree[u].parent != (tsk_id_t) self->num_nodes
           || self->num_children[u] > 0;
}

/* Move the traceback's tree to the next tree in the specified direction.
 * The child lists are kept up to date if children is not NULL, as seeded
 * runs need for their draws. If gap is not NULL, the nodes that enter the
 * tree have gap_site recorded there: during a reverse step, they are the
 * nodes that are absent to the right, at the transition into gap_site. */
static void
tsls_state_traceback_step(tsls_state_t *self, tsk_tree_position_t *tp, int direction,
    tsls_children_t *children, tsk_id_t *gap, tsk_id_t gap_site)
{
    tsls_node_t *restrict tree = self->tree;
    int32_t *restrict num_children = self->num_children;
    const tsk_id_t virtual_root = (tsk_id_t) self->num_nodes;
    const tsls_edge_t *restrict in;
    const tsls_edge_t *restrict out;
    tsk_id_t j;
    bool valid;

    valid = direction == TSK_DIR_FORWARD ? tsk_tree_position_next(tp)
                                         : tsk_tree_position_prev(tp);
    assert(valid);
    (void) valid;
    out = tsls_index_get_edges(self->index, tp->out.order);
    in = tsls_index_get_edges(self->index, tp->in.order);
    if (gap != NULL) {
        /* Moving left, each node entering from an interval where it was
         * absent is a forced switch source for the transition at gap_site. */
        for (j = tp->in.start; j != tp->in.stop; j += direction) {
            if (!tsls_state_traceback_in_tree(self, in[j].child)) {
                gap[in[j].child] = gap_site;
            }
            if (!tsls_state_traceback_in_tree(self, in[j].parent)) {
                gap[in[j].parent] = gap_site;
            }
        }
    }
    for (j = tp->out.start; j != tp->out.stop; j += direction) {
        if (children != NULL) {
            tsls_children_unlink(children, out[j].parent, out[j].child);
        }
        tree[out[j].child].parent = virtual_root;
        num_children[out[j].parent]--;
    }
    for (j = tp->in.start; j != tp->in.stop; j += direction) {
        if (children != NULL) {
            tsls_children_link(children, in[j].parent, in[j].child);
        }
        tree[in[j].child].parent = in[j].parent;
        num_children[in[j].parent]++;
    }
}

/* Returns the allele of u in the traceback's tree, at the site whose
 * allelic states are set (see tsls_viterbi_run_traceback). */
static inline tsls_allele_t
tsls_state_traceback_allele(const tsls_node_t *restrict tree, tsk_id_t u)
{
    while (tree[u].allelic_state == TSK_NULL) {
        u = tree[u].parent;
    }
    return tree[u].allelic_state;
}

/* Build the traceback's tree at position x: the tree with parent links
 * only, in which the parent of a root is the virtual root, and with the
 * child lists if children is not NULL. The tree position must be null. */
static int
tsls_state_init_traceback_tree(
    tsls_state_t *self, tsk_tree_position_t *tp, double x, tsls_children_t *children)
{
    tsls_node_t *tree = self->tree;
    const tsk_id_t virtual_root = (tsk_id_t) self->num_nodes;
    const tsls_edge_t *in;
    tsk_id_t u, j;
    int ret;
    /* Build the tree at the last site, and then go through the trees in
     * reverse, running the traceback at each site. The forward pass left
     * the number of children of each node in this tree. */
    for (u = 0; u < virtual_root; u++) {
        tree[u].parent = virtual_root;
        tree[u].allelic_state = TSK_NULL;
        tree[u].traceback_flag = self->likelihood[u].value >= 0 ? 1 : -1;
    }
    tree[virtual_root].parent = NULL_NODE;

    if (children != NULL) {
        tsls_children_clear(children, self->num_nodes);
    }
    ret = seek_tree_position(tp, x);
    if (ret != 0) {
        return ret;
    }
    in = tsls_index_get_edges(self->index, tp->in.order);
    for (j = tp->in.start; j != tp->in.stop; j += tp->direction) {
        if (seek_edge_covers(tp, &in[j], x)) {
            tree[in[j].child].parent = in[j].parent;
            if (children != NULL) {
                tsls_children_link(children, in[j].parent, in[j].child);
            }
        }
    }
    return 0;
}

/*===================================================================
 * Forward
 *===================================================================
 */

/* Recombination redistributes the total probability over the states at the
 * previous site, including nodes that have since left the tree, so we
 * compute the total at the end of each site and use it at the next. At the
 * first site, previous_total is negative and we use the current total.
 * left_total is the sum of the likelihoods of the nodes that have left the
 * tree since the last site, and is set to zero for the next. */
static int WARN_UNUSED
tsls_forward_process_site(tsls_forward_t *self, const tsk_id_t site,
    const tsls_allele_t state, const double rho, const double mu, double *previous_total,
    double *left_total, tsls_compressed_matrix_t *output)
{
    tsls_likelihood_t *restrict L = self->state.likelihood;
    int ret = 0;
    const tsk_id_t *restrict L_nodes = self->state.likelihood_nodes;
    tsls_node_t *restrict tree = self->state.tree;
    const double n = tsls_model_num_nodes(self->state.index, self->state.model, site);
    const double num_alleles = (double) self->state.index->num_alleles[site];
    const tsls_allele_t ancestral_state = self->state.index->ancestral_state[site];
    tsk_id_t *restrict touched = self->state.likelihood_nodes_tmp;
    int num_touched = 0;
    double total, recombining, normalisation_factor, p_e;
    tsk_id_t u;
    int j;

    tsls_state_insert_mutation_likelihoods(&self->state, site);
    tsls_state_compute_num_inheriting(
        &self->state, self->num_below, self->num_inheriting, NULL, site);
    total = *previous_total;
    if (total < 0) {
        total = tsls_state_total_likelihood(&self->state, self->num_inheriting);
    }
    /* What each node gets by recombination: from every node of the last
     * site, and in the conserving model the rest of the nodes that have
     * left the tree since */
    recombining = rho / n * total;
    if (tsls_model_is_conserving(self->state.model)) {
        recombining += (1 - rho) * *left_total / n;
    }
    *left_total = 0;
    tsls_state_set_allelic_state(&self->state, site);
    for (j = 0; j < self->state.num_likelihood_nodes; j++) {
        u = L_nodes[j];
        p_e = emission_probability(
            get_memoised_allelic_state(tree, u, ancestral_state, touched, &num_touched),
            state, mu, num_alleles);
        L[u].value = (L[u].value * (1 - rho) + recombining) * p_e;
    }
    clear_touched_allelic_state(tree, touched, num_touched);
    tsls_state_unset_allelic_state(&self->state, site);
    normalisation_factor
        = tsls_state_total_likelihood(&self->state, self->num_inheriting);
    if (!(normalisation_factor > 0)) {
        ret = TSLS_ERR_MATCH_IMPOSSIBLE;
        goto out;
    }
    for (j = 0; j < self->state.num_likelihood_nodes; j++) {
        u = L_nodes[j];
        L[u].value = TSK_MAX(L[u].value / normalisation_factor, DBL_MIN);
    }
    *previous_total = tsls_state_total_likelihood(&self->state, self->num_inheriting);
    ret = tsls_compressed_matrix_store_site(output, site, normalisation_factor,
        self->state.num_likelihood_nodes, L_nodes, L);
    if (ret != 0) {
        goto out;
    }
    tsls_state_coalesce_likelihoods(&self->state, false);
out:
    return ret;
}

/* The forward algorithm over all the sites, of which there is at least
 * one. */
static int WARN_UNUSED
tsls_forward_run_sites(tsls_forward_t *self, const tsls_allele_t *haplotype,
    tsls_compressed_matrix_t *output)
{
    const double *restrict recombination_probability
        = self->state.recombination_probability;
    const double *restrict mismatch_probability = self->state.mismatch_probability;
    int ret = 0;
    tsk_tree_position_t tp;
    const double *restrict position = self->state.index->sites_position;
    const tsk_id_t num_sites = (tsk_id_t) self->state.index->num_sites;
    int32_t *num_below = self->num_below;
    double previous_total = -1;
    /* The sum of the likelihoods of the nodes that have left the tree
     * since the last site, for the conserving model */
    double left_total = 0;
    /* The algorithm starts from the uniform distribution over the nodes,
     * and a node that enters the tree has likelihood 0 */
    tsls_likelihood_t root, entering;
    tsk_id_t site;
    int num_left;
    bool valid;

    tsk_tree_position_init(&tp, self->state.index->tree_sequence, 0);
    ret = check_haplotype(self->state.index, haplotype, 0, num_sites);
    if (ret != 0) {
        goto out;
    }
    root.value = 1 / tsls_model_num_nodes(self->state.index, self->state.model, 0);
    root.ancestor = NULL_NODE;
    root.site = 0;
    root.current = root.value;
    entering.value = 0;
    entering.ancestor = NULL_NODE;
    entering.site = 0;
    entering.current = entering.value;
    ret = tsls_state_init(&self->state, &tp, position[0], &root, num_below, NULL);
    if (ret != 0) {
        goto out;
    }
    for (site = 0; site < num_sites; site++) {
        while (!(
            tp.interval.left <= position[site] && position[site] < tp.interval.right)) {
            valid = tsk_tree_position_next(&tp);
            assert(valid);
            (void) valid;
            num_left = tsls_state_update_tree(
                &self->state, &tp, &entering, NULL, num_below, NULL);
            tsls_state_sum_left_nodes(&self->state, num_left, &left_total);
            tsls_state_remove_left_nodes(&self->state, num_left, NULL);
        }
        if (self->state.flags & TSLS_EXTENDED_CHECKS) {
            tsls_state_check(&self->state);
        }
        ret = tsls_forward_process_site(self, site, haplotype[site],
            recombination_probability[site], mismatch_probability[site], &previous_total,
            &left_total, output);
        if (ret != 0) {
            goto out;
        }
    }
out:
    tsk_tree_position_free(&tp);
    return ret;
}

int
tsls_forward_alloc(tsls_forward_t *self, const tsls_index_t *index, int model, int flags)
{
    int ret = 0;

    memset(self, 0, sizeof(*self));
    ret = tsls_state_alloc(&self->state, index, model, flags);
    if (ret != 0) {
        goto out;
    }
    ret = tsls_counts_alloc(&self->num_below, &self->num_inheriting, index->num_nodes);
out:
    return ret;
}

int
tsls_forward_free(tsls_forward_t *self)
{
    tsls_large_free_array(self->num_below, self->state.num_nodes);
    tsls_large_free_array(self->num_inheriting, self->state.num_nodes);
    tsls_state_free(&self->state);
    return 0;
}

int
tsls_forward_run(tsls_forward_t *self, const tsls_allele_t *haplotype,
    const double *recombination_probability, const double *mismatch_probability,
    tsls_compressed_matrix_t *output)
{
    int ret = 0;

    if (output->num_sites != self->state.index->num_sites) {
        ret = TSLS_ERR_BAD_SITE_RANGE;
        goto out;
    }
    if (self->state.index->num_sites > 0) {
        tsls_state_set_probabilities(
            &self->state, recombination_probability, mismatch_probability);
        ret = tsls_forward_run_sites(self, haplotype, output);
        tsls_state_clear_probabilities(&self->state);
    }
out:
    return ret;
}

/*===================================================================
 * Backward
 *===================================================================
 */

/* The backward transition from site l to site l - 1 depends on the tree at
 * site l - 1 (nodes may have entered or left the tree), so we apply it
 * lazily when we reach site l - 1, using these saved values from site l.
 */
typedef struct {
    bool pending;
    double total;
    double rho;
    /* The number of nodes that a recombination chooses among at site l */
    double n;
    double normalisation_factor;
    /* The value of a node that enters the tree before site l - 1 */
    double entering_value;
} backward_transition_t;

static int WARN_UNUSED
tsls_backward_process_site(tsls_backward_t *self, const tsk_id_t site,
    const tsls_allele_t state, const double rho, const double mu,
    const double *forward_normalisation_factor, backward_transition_t *transition,
    tsls_compressed_matrix_t *output)
{
    tsls_likelihood_t *restrict L = self->state.likelihood;
    int ret = 0;
    const tsk_id_t *restrict L_nodes = self->state.likelihood_nodes;
    tsls_node_t *restrict tree = self->state.tree;
    const double num_alleles = (double) self->state.index->num_alleles[site];
    const tsls_allele_t ancestral_state = self->state.index->ancestral_state[site];
    tsk_id_t *restrict touched = self->state.likelihood_nodes_tmp;
    int num_touched = 0;
    double x;
    tsk_id_t u;
    int j;

    if (transition->pending) {
        for (j = 0; j < self->state.num_likelihood_nodes; j++) {
            u = L_nodes[j];
            x = (1 - transition->rho) * L[u].value
                + transition->rho * transition->total / transition->n;
            L[u].value = TSK_MAX(x / transition->normalisation_factor, DBL_MIN);
        }
    }
    tsls_state_insert_mutation_likelihoods(&self->state, site);
    ret = tsls_compressed_matrix_store_site(output, site,
        forward_normalisation_factor[site], self->state.num_likelihood_nodes, L_nodes,
        L);
    if (ret != 0) {
        goto out;
    }
    tsls_state_compute_num_inheriting(
        &self->state, self->num_below, self->num_inheriting, NULL, site);
    tsls_state_set_allelic_state(&self->state, site);
    for (j = 0; j < self->state.num_likelihood_nodes; j++) {
        u = L_nodes[j];
        L[u].value *= emission_probability(
            get_memoised_allelic_state(tree, u, ancestral_state, touched, &num_touched),
            state, mu, num_alleles);
    }
    clear_touched_allelic_state(tree, touched, num_touched);
    tsls_state_unset_allelic_state(&self->state, site);
    transition->pending = true;
    transition->total = tsls_state_total_likelihood(&self->state, self->num_inheriting);
    transition->rho = rho;
    transition->n = tsls_model_num_nodes(self->state.index, self->state.model, site);
    transition->normalisation_factor = forward_normalisation_factor[site];
    if (tsls_model_is_conserving(self->state.model)) {
        /* A node that enters the tree before the next site to the left
         * can only recombine into this one. The transition takes x to
         * (1 - rho) x + rho total / n, which is total / n when x is. */
        transition->entering_value = transition->total / transition->n;
    }
    tsls_state_coalesce_likelihoods(&self->state, false);
out:
    return ret;
}

/* The backward algorithm over all the sites, of which there is at least
 * one, from the last to the first. */
static int WARN_UNUSED
tsls_backward_run_sites(tsls_backward_t *self, const tsls_allele_t *haplotype,
    const double *forward_normalisation_factor, tsls_compressed_matrix_t *output)
{
    const double *restrict recombination_probability
        = self->state.recombination_probability;
    const double *restrict mismatch_probability = self->state.mismatch_probability;
    int ret = 0;
    tsk_tree_position_t tp;
    backward_transition_t transition;
    const double *restrict position = self->state.index->sites_position;
    const tsk_id_t num_sites = (tsk_id_t) self->state.index->num_sites;
    int32_t *num_below = self->num_below;
    /* The algorithm starts from 1 at every node. A node that enters the
     * tree has the value that the transition gives it. */
    tsls_likelihood_t root, entering;
    tsk_id_t site;
    int num_left;
    bool valid;

    tsk_tree_position_init(&tp, self->state.index->tree_sequence, 0);
    ret = check_haplotype(self->state.index, haplotype, 0, num_sites);
    if (ret != 0) {
        goto out;
    }
    root.value = 1;
    root.ancestor = NULL_NODE;
    root.site = 0;
    root.current = root.value;
    entering.ancestor = NULL_NODE;
    entering.site = 0;
    ret = tsls_state_init(
        &self->state, &tp, position[num_sites - 1], &root, num_below, NULL);
    if (ret != 0) {
        goto out;
    }
    transition.pending = false;
    transition.entering_value = 0;
    for (site = num_sites - 1; site >= 0; site--) {
        while (!(
            tp.interval.left <= position[site] && position[site] < tp.interval.right)) {
            valid = tsk_tree_position_prev(&tp);
            assert(valid);
            (void) valid;
            entering.value = transition.entering_value;
            entering.current = entering.value;
            num_left = tsls_state_update_tree(
                &self->state, &tp, &entering, NULL, num_below, NULL);
            tsls_state_remove_left_nodes(&self->state, num_left, NULL);
        }
        if (self->state.flags & TSLS_EXTENDED_CHECKS) {
            tsls_state_check(&self->state);
        }
        ret = tsls_backward_process_site(self, site, haplotype[site],
            recombination_probability[site], mismatch_probability[site],
            forward_normalisation_factor, &transition, output);
        if (ret != 0) {
            goto out;
        }
    }
out:
    tsk_tree_position_free(&tp);
    return ret;
}

int
tsls_backward_alloc(
    tsls_backward_t *self, const tsls_index_t *index, int model, int flags)
{
    int ret = 0;

    memset(self, 0, sizeof(*self));
    ret = tsls_state_alloc(&self->state, index, model, flags);
    if (ret != 0) {
        goto out;
    }
    ret = tsls_counts_alloc(&self->num_below, &self->num_inheriting, index->num_nodes);
out:
    return ret;
}

int
tsls_backward_free(tsls_backward_t *self)
{
    tsls_large_free_array(self->num_below, self->state.num_nodes);
    tsls_large_free_array(self->num_inheriting, self->state.num_nodes);
    tsls_state_free(&self->state);
    return 0;
}

int
tsls_backward_run(tsls_backward_t *self, const tsls_allele_t *haplotype,
    const double *recombination_probability, const double *mismatch_probability,
    const double *forward_normalisation_factor, tsls_compressed_matrix_t *output)
{
    int ret = 0;
    size_t j;

    if (output->num_sites != self->state.index->num_sites) {
        ret = TSLS_ERR_BAD_SITE_RANGE;
        goto out;
    }
    for (j = 0; j < self->state.index->num_sites; j++) {
        if (!(forward_normalisation_factor[j] > 0)) {
            ret = TSLS_ERR_BAD_NORMALISATION_FACTOR;
            goto out;
        }
    }
    if (self->state.index->num_sites > 0) {
        tsls_state_set_probabilities(
            &self->state, recombination_probability, mismatch_probability);
        ret = tsls_backward_run_sites(
            self, haplotype, forward_normalisation_factor, output);
        tsls_state_clear_probabilities(&self->state);
    }
out:
    return ret;
}

/*===================================================================
 * Path sampler
 *===================================================================
 */

/* What the path sampler keeps of the nodes that have left the tree (see
 * tsls_state_update_tree): their total weight, and one of them drawn with
 * probability in proportion to its weight. */
static inline void
tsls_path_sampler_left_node(tsls_path_sampler_t *self, int num_left)
{
    const tsls_likelihood_t *restrict L = self->state.likelihood;
    const tsk_id_t *restrict left = self->state.likelihood_nodes_tmp;
    tsk_id_t u;
    int k;

    for (k = 0; k < num_left; k++) {
        u = left[k];
        /* A weighted reservoir of departing nodes. Nodes that enter
         * and leave again between sites have zero weight. */
        if (isfinite(L[u].value)) {
            self->left_cost = tsls_sum_cost(self->left_cost, L[u].value);
            if (self->left.node == NULL_NODE
                || tsls_draw_uniform(
                       self->seed, self->last_site + 1, TSLS_STREAM_LEFT, u)
                       < exp(self->left_cost - L[u].value)) {
                self->left = (tsls_sample_link_t) { u, L[u].site };
            }
        }
    }
}

/* Posterior sampling keeps negative log forward weights. A tiny prefix
 * weight can recover when later observations rule out its competitors.
 * Shift by the best cost before summing to retain the normalisation factor
 * even when every unnormalised probability would underflow. */
static double
tsls_path_sampler_total_cost(const tsls_path_sampler_t *self)
{
    const tsk_id_t *nodes = self->state.likelihood_nodes;
    const tsls_likelihood_t *L = self->state.likelihood;
    double best = INFINITY, sum = 0;
    for (int j = 0; j < self->state.num_likelihood_nodes; j++) {
        best = TSK_MIN(best, L[nodes[j]].value);
    }
    if (isfinite(best)) {
        for (int j = 0; j < self->state.num_likelihood_nodes; j++) {
            tsk_id_t u = nodes[j];
            sum += (double) self->num_inheriting[u] * exp(best - L[u].value);
        }
        best -= log(sum);
    }
    return best;
}

/* Draw a node by forward mass. Within a listed node's group every member
 * has the same weight. Use the residual of the draw as a rank and descend
 * by subtree size, skipping groups rooted at other listed nodes. */
static tsls_sample_link_t
tsls_path_sampler_draw_node(
    tsls_path_sampler_t *self, tsk_id_t site, uint64_t stream, double total_cost)
{
    double target = tsls_draw_uniform(self->seed, site, stream, 0);
    double value, mass;
    int64_t rank = 0, count;
    tsk_id_t u, child, group = NULL_NODE;
    for (int j = 0; j < self->state.num_likelihood_nodes; j++) {
        u = self->state.likelihood_nodes[j];
        value = exp(total_cost - self->state.likelihood[u].value);
        if (value > 0) {
            group = u;
            count = self->num_inheriting[u];
            mass = (double) count * value;
            /* Fall back to the last member if the target rounds up. */
            rank = count - 1;
            if (target < mass) {
                rank = TSK_MIN(rank, (int64_t) (target / value));
                break;
            }
            target -= mass;
        }
    }
    assert(group != NULL_NODE);
    u = group;
    while (rank > 0) {
        rank--; /* u is first in its subtree. */
        for (child = self->children.first[u]; child != NULL_NODE;
            child = self->children.next[child]) {
            if (self->state.likelihood[child].value == NULL_LIKELIHOOD) {
                count = self->stamp_site[child] == site ? self->num_inheriting[child]
                                                        : self->num_below[child];
                if (rank < count) {
                    break;
                }
                rank -= count;
            }
        }
        assert(child != NULL_NODE);
        u = child;
    }
    return (tsls_sample_link_t) { u, self->state.likelihood[group].site };
}

/* Sample a predecessor conditional on recombination. Its distribution is
 * independent of the destination, so all destinations share this draw.
 * The caller has folded each source's transition rate into its cost. */
static tsls_sample_link_t
tsls_path_sampler_draw_source(tsls_path_sampler_t *self, tsk_id_t site,
    double stay_mass_cost, double left_cost, double total_cost)
{
    if (isfinite(left_cost)
        && tsls_draw_uniform(self->seed, site, TSLS_STREAM_FROM_LEFT, 0)
               < exp(total_cost - left_cost)) {
        return self->left;
    }
    return tsls_path_sampler_draw_node(self, site, TSLS_STREAM_STAY, stay_mass_cost);
}

static int
tsls_path_sampler_process_site(
    tsls_path_sampler_t *self, tsk_id_t site, tsls_allele_t state)
{
    const tsls_index_t *index = self->state.index;
    tsls_likelihood_t *L = self->state.likelihood;
    tsk_id_t *touched = self->state.likelihood_nodes_tmp;
    int num_touched = 0;
    double rho = self->state.recombination_probability[site];
    double mu = self->state.mismatch_probability[site];
    double n = tsls_model_num_nodes(index, self->state.model, site);
    double stay_cost = neg_log1p(-rho), rho_cost = neg_log(rho);
    double match_cost = neg_log1p(-((double) index->num_alleles[site] - 1) * mu);
    double mismatch_cost = neg_log(mu);
    double switch_threshold = INFINITY;

    tsls_state_insert_mutation_likelihoods(&self->state, site);
    tsls_state_compute_num_inheriting(
        &self->state, self->num_below, self->num_inheriting, self->stamp_site, site);
    /* Between sites the normalised weights initially sum to one. Sum the
     * continuous part directly if any nodes left, to avoid cancellation. */
    double staying = site == self->start_site || isfinite(self->left_cost)
                         ? tsls_path_sampler_total_cost(self)
                         : 0;
    double leaving
        = self->left_cost + (tsls_model_is_conserving(self->state.model) ? 0 : rho_cost);
    double source_cost = tsls_sum_cost(staying + rho_cost, leaving);
    double recomb_cost = source_cost + log(n);
    if (site > self->start_site && isfinite(source_cost)) {
        self->predecessor[site - self->start_site]
            = tsls_path_sampler_draw_source(self, site, staying, leaving, source_cost);
        /* Draw a switch if U/(1-U) is below the odds of recombining
         * against staying. A single path visits one destination per site,
         * so the same U can serve all destinations. */
        double draw = tsls_draw_uniform(self->seed, site, TSLS_STREAM_RECOMBINE, 0);
        switch_threshold = recomb_cost + log(draw) - log1p(-draw);
    }
    tsls_state_set_allelic_state(&self->state, site);
    for (int j = 0; j < self->state.num_likelihood_nodes; j++) {
        tsk_id_t u = self->state.likelihood_nodes[j];
        tsls_allele_t allele = get_memoised_allelic_state(
            self->state.tree, u, index->ancestral_state[site], touched, &num_touched);
        double stay = L[u].value + stay_cost;
        double incoming = tsls_sum_cost(stay, recomb_cost);
        if (stay > switch_threshold) {
            L[u].site = site;
        }
        L[u].value = incoming
                     + (state == TSLS_MISSING_DATA || state == allele ? match_cost
                                                                      : mismatch_cost);
    }
    clear_touched_allelic_state(self->state.tree, touched, num_touched);
    tsls_state_unset_allelic_state(&self->state, site);
    double total_cost = tsls_path_sampler_total_cost(self);
    if (!isfinite(total_cost)) {
        return TSLS_ERR_ZERO_PATH_WEIGHT;
    }
    self->log_likelihood -= total_cost;
    for (int j = 0; j < self->state.num_likelihood_nodes; j++) {
        L[self->state.likelihood_nodes[j]].value -= total_cost;
    }
    if (site == self->end_site - 1) {
        self->end = tsls_path_sampler_draw_node(self, site, TSLS_STREAM_END, 0);
    }
    tsls_state_coalesce_likelihoods(&self->state, true);
    return 0;
}

/* The forward pass that samples a path, over the sites [start, end). */
static int WARN_UNUSED
tsls_path_sampler_run_sites(tsls_path_sampler_t *self, tsk_id_t start, tsk_id_t end,
    const tsls_allele_t *haplotype)
{
    int ret = 0;
    tsk_tree_position_t tp;
    const double *restrict position = self->state.index->sites_position;
    /* The numbers of nodes below each node are kept for the sums over the
     * nodes, and the child lists to draw a node among those that inherit a
     * value, by going down the tree from the node that has it */
    int32_t *num_below = self->num_below;
    tsls_children_t *children = &self->children;
    /* The values are costs, as in Viterbi: a node that enters the tree can
     * only be reached by a recombination */
    tsls_likelihood_t root, entering;
    tsk_id_t site;
    int num_left;
    bool valid;

    tsk_tree_position_init(&tp, self->state.index->tree_sequence, 0);
    ret = check_haplotype(self->state.index, haplotype, start, end);
    if (ret != 0) {
        goto out;
    }
    /* The site of a value is that of the last switch on the path to it,
     * which starts as the site before the first */
    self->last_site = start - 1;
    self->start_site = start;
    self->end_site = end;
    /* The uniform distribution over the nodes */
    root.value = log(tsls_model_num_nodes(self->state.index, self->state.model, start));
    root.ancestor = NULL_NODE;
    root.site = self->last_site;
    root.current = root.value;
    entering.value = INFINITY;
    entering.ancestor = NULL_NODE;
    entering.current = entering.value;
    /* No node has been stamped with a site (see
     * tsls_state_compute_num_inheriting) */
    memset(self->stamp_site, 0xff, self->state.num_nodes * sizeof(*self->stamp_site));
    ret = tsls_state_init(
        &self->state, &tp, position[start], &root, num_below, children);
    if (ret != 0) {
        goto out;
    }
    for (site = start; site < end; site++) {
        self->left.node = NULL_NODE;
        self->left_cost = INFINITY;
        while (!(
            tp.interval.left <= position[site] && position[site] < tp.interval.right)) {
            valid = tsk_tree_position_next(&tp);
            assert(valid);
            (void) valid;
            entering.site = self->last_site;
            num_left = tsls_state_update_tree(
                &self->state, &tp, &entering, NULL, num_below, children);
            tsls_path_sampler_left_node(self, num_left);
            tsls_state_remove_left_nodes(&self->state, num_left, NULL);
        }
        if (self->state.flags & TSLS_EXTENDED_CHECKS) {
            tsls_state_check(&self->state);
        }
        ret = tsls_path_sampler_process_site(self, site, haplotype[site]);
        if (ret != 0) {
            goto out;
        }
        self->last_site = site;
    }
out:
    tsk_tree_position_free(&tp);
    return ret;
}

/* Follow the sampled links, visiting the trees to read the copied alleles
 * and to distinguish a switch back to the same node across a gap. */
static int
tsls_path_sampler_run_traceback(tsls_path_sampler_t *self, tsk_id_t start, tsk_id_t end,
    tsls_allele_t *match, size_t *path_length, double *left, double *right,
    tsk_id_t *parent)
{
    tsk_tree_position_t tp;
    const double *position = self->state.index->sites_position;
    tsls_sample_link_t link = self->end;
    size_t k = 0;
    int ret;

    tsk_tree_position_init(&tp, self->state.index->tree_sequence, 0);
    ret = tsls_state_init_traceback_tree(&self->state, &tp, position[end - 1], NULL);
    if (ret != 0) {
        goto out;
    }
    right[0] = end == (tsk_id_t) self->state.index->num_sites
                   ? self->state.index->sequence_length
                   : position[end];
    parent[0] = link.node;
    for (tsk_id_t j = end - 1; j >= start; j--) {
        self->state.tree[self->state.num_nodes].allelic_state
            = self->state.index->ancestral_state[j];
        tsls_state_set_allelic_state(&self->state, j);
        match[j] = tsls_state_traceback_allele(self->state.tree, link.node);
        tsls_state_clear_allelic_state(&self->state, j);
        if (j > start) {
            bool continuous = true;
            while (position[j - 1] < tp.interval.left) {
                tsls_state_traceback_step(
                    &self->state, &tp, TSK_DIR_REVERSE, NULL, NULL, 0);
                continuous = continuous
                             && tsls_state_traceback_in_tree(&self->state, link.node);
            }
            if (j == link.site) {
                link = self->predecessor[j - start];
                if (link.node != parent[k] || !continuous) {
                    left[k++] = position[j];
                    right[k] = position[j];
                    parent[k] = link.node;
                }
            }
        }
    }
    left[k] = start == 0 ? 0 : position[start];
    *path_length = k + 1;
out:
    tsk_tree_position_free(&tp);
    return ret;
}

int
tsls_path_sampler_alloc(
    tsls_path_sampler_t *self, const tsls_index_t *index, int model, int flags)
{
    int ret = 0;
    const size_t N = index->num_nodes;

    memset(self, 0, sizeof(*self));
    ret = tsls_state_alloc(&self->state, index, model, flags);
    if (ret != 0) {
        goto out;
    }
    ret = tsls_counts_alloc(&self->num_below, &self->num_inheriting, N);
    if (ret != 0) {
        goto out;
    }
    self->children.first = tsls_large_alloc((N + 1) * sizeof(*self->children.first));
    self->children.next = tsls_large_alloc((N + 1) * sizeof(*self->children.next));
    self->children.prev = tsls_large_alloc((N + 1) * sizeof(*self->children.prev));
    self->stamp_site = tsls_large_alloc((N + 1) * sizeof(*self->stamp_site));
    self->predecessor = malloc((index->num_sites + 1) * sizeof(*self->predecessor));
    if (self->children.first == NULL || self->children.next == NULL
        || self->children.prev == NULL || self->stamp_site == NULL
        || self->predecessor == NULL) {
        ret = TSLS_ERR_NO_MEMORY;
        goto out;
    }
out:
    return ret;
}

int
tsls_path_sampler_free(tsls_path_sampler_t *self)
{
    tsls_large_free_array(self->num_below, self->state.num_nodes);
    tsls_large_free_array(self->num_inheriting, self->state.num_nodes);
    tsls_large_free_array(self->children.first, self->state.num_nodes);
    tsls_large_free_array(self->children.next, self->state.num_nodes);
    tsls_large_free_array(self->children.prev, self->state.num_nodes);
    tsls_large_free_array(self->stamp_site, self->state.num_nodes);
    tsls_safe_free(self->predecessor);
    tsls_state_free(&self->state);
    return 0;
}

int
tsls_path_sampler_run(tsls_path_sampler_t *self, const tsls_allele_t *haplotype,
    const double *recombination_probability, const double *mismatch_probability,
    uint64_t seed, tsk_id_t start, tsk_id_t end, tsls_allele_t *matched_haplotype,
    size_t *path_length, double *path_left, double *path_right, tsk_id_t *path_parent,
    double *log_likelihood)
{
    int ret = 0;

    if (start < 0 || end > (tsk_id_t) self->state.index->num_sites || start >= end) {
        ret = TSLS_ERR_BAD_SITE_RANGE;
        goto out;
    }
    ret = check_probabilities(
        self->state.index, recombination_probability, mismatch_probability, start, end);
    if (ret != 0) {
        goto out;
    }
    tsls_state_set_probabilities(
        &self->state, recombination_probability, mismatch_probability);
    self->seed = seed;
    self->log_likelihood = 0;
    ret = tsls_path_sampler_run_sites(self, start, end, haplotype);
    if (ret == 0) {
        ret = tsls_path_sampler_run_traceback(self, start, end, matched_haplotype,
            path_length, path_left, path_right, path_parent);
        *log_likelihood = self->log_likelihood;
    }
out:
    tsls_state_clear_probabilities(&self->state);
    return ret;
}

/*===================================================================
 * Viterbi
 *===================================================================
 */

/* Returns the cost of a node whose cost last changed to cost at site,
 * after the last site processed: cost lowered by the smallest ceiling of
 * the sites after site. The stack holds the strictly increasing ceilings
 * back from the last site, so the smallest is that of the first entry
 * after site. */
static inline double
tsls_viterbi_deferred_cost(const tsls_viterbi_t *self, double cost, int32_t site)
{
    const int32_t *restrict stack_site = self->ceiling_stack_site;
    int lo = 0;
    int hi = self->ceiling_stack_size;
    int mid;

    while (lo < hi) {
        mid = lo + (hi - lo) / 2;
        if (stack_site[mid] <= site) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < self->ceiling_stack_size ? TSK_MIN(cost, self->ceiling_stack_value[lo])
                                         : cost;
}

/* Returns whether two costs at the current site are equivalent: equal, or
 * both dead (at least dead_cost, the next site's ceiling). Dead regions
 * cost the next site's ceiling plus their emission there, with the flag
 * set, whatever their costs here, and neither can be the best here
 * (dead_cost is only finite if it is above the best). */
static inline bool
tsls_viterbi_equivalent_costs(const tsls_viterbi_t *self, double x, double y)
{
    return x == y || (x >= self->dead_cost && y >= self->dead_cost);
}

/* Check what Viterbi keeps with the values of the nodes. */
static void
tsls_viterbi_check_costs(const tsls_viterbi_t *self)
{
    int j;
    tsk_id_t u;

    /* A listed node's cost last changed at a site already processed,
     * and its state gives its cost (cached in current) */
    for (j = 0; j < self->state.num_likelihood_nodes; j++) {
        u = self->state.likelihood_nodes[j];
        assert(self->state.likelihood[u].site <= self->last_site);
        assert(self->currents_stale
               || tsls_viterbi_deferred_cost(self, self->state.likelihood[u].value,
                      self->state.likelihood[u].site)
                      == self->state.likelihood[u].current);
    }
    for (j = 1; j < self->ceiling_stack_size; j++) {
        assert(self->ceiling_stack_site[j - 1] < self->ceiling_stack_site[j]);
        assert(self->ceiling_stack_value[j - 1] < self->ceiling_stack_value[j]);
    }
    (void) u;
}

int
tsls_viterbi_print_state(tsls_viterbi_t *self, FILE *out)
{
    fprintf(out, "HMM state\n");
    tsls_state_print(&self->state, out);
    /* The traceback is only held during a Viterbi run, so there is none to
     * print between runs */
    tsls_blockalloc_print_state(&self->traceback_allocator, out);
    return 0;
}

/* Compute the per-site Viterbi costs from the probabilities of the run (see
 * tsls_viterbi_t) for the sites [start, end): only for the window, as short windows
 * (tsinfer's early ancestors) are matched against long sequences. */
static void
tsls_viterbi_compute_costs(tsls_viterbi_t *self, tsk_id_t start, tsk_id_t end)
{
    double n, r, mu, num_alleles, stay, match, mismatch, base, odds;
    tsk_id_t j;

    if (start < end) {
        /* A path starts with the weight that the forward algorithm gives
         * each node before the first emission: 1 / n on each node in the
         * first tree, and then the first site's transition, in which the
         * recombining part of all of them is shared out again. This is the
         * same for every node, so it only scales the likelihood of the
         * path. */
        n = tsls_model_num_nodes(self->state.index, self->state.model, start);
        r = self->state.recombination_probability[start];
        self->start_cost = neg_log(
            (1 - r + r * (double) self->state.index->num_tree_nodes[start] / n) / n);
    }

    for (j = start; j < end; j++) {
        n = tsls_model_num_nodes(self->state.index, self->state.model, j);
        r = self->state.recombination_probability[j];
        mu = self->state.mismatch_probability[j];
        num_alleles = (double) self->state.index->num_alleles[j];
        /* Staying has probability s = 1 - r + r / n, a switch r / n and a
         * forced switch 1 / n. Relative to staying, the costs of the two
         * switches are
         *
         *     log(s n / r) = log(1 + n (1 - r) / r)
         *     log(s n) = log(1 + (n - 1) (1 - r)),
         *
         * which are computed in the second form: no rounding can then make
         * a cost negative, or the forced cost more than the other. When a
         * recombination is certain, all three have probability 1 / n and
         * both costs are zero. The difference of the logs of two
         * probabilities is zero there only up to rounding. For a rate so
         * small that n (1 - r) / r is too large for a double, the 1 is
         * nothing beside it, and the cost is the difference of the logs,
         * which is nowhere near zero. */
        stay = neg_log1p(r / n - r);
        self->stay_cost[j] = stay;
        if (r >= 1) {
            self->switch_cost[j] = 0;
            self->forced_cost[j] = 0;
        } else {
            odds = n * (1 - r) / r;
            if (r > 0 && odds == INFINITY) {
                self->switch_cost[j] = log(n * (1 - r)) - log(r);
            } else {
                self->switch_cost[j] = log1p(odds);
            }
            self->forced_cost[j] = log1p((n - 1) * (1 - r));
        }
        match = neg_log1p(-(num_alleles - 1) * mu);
        mismatch = neg_log(mu);
        base = TSK_MIN(match, mismatch);
        self->emission_base[j] = base;
        if (base == INFINITY) {
            self->match_cost[j] = INFINITY;
            self->mismatch_cost[j] = INFINITY;
        } else {
            self->match_cost[j] = match - base;
            self->mismatch_cost[j] = mismatch - base;
        }
    }
}

int
tsls_viterbi_alloc(tsls_viterbi_t *self, const tsls_index_t *index, int model, int flags)
{
    int ret = 0;
    const size_t N = index->num_nodes;

    memset(self, 0, sizeof(*self));
    self->sparse_min_sites = TSLS_DEFAULT_SPARSE_MIN_SITES;
    ret = tsls_state_alloc(&self->state, index, model, flags);
    if (ret != 0) {
        goto out;
    }
    self->traceback = calloc(self->state.index->num_sites + 1, sizeof(*self->traceback));
    self->max_likelihood_node
        = malloc((self->state.index->num_sites + 1) * sizeof(tsk_id_t));

    self->values_tmp = tsls_large_alloc((N + 1) * sizeof(*self->values_tmp));
    self->traceback_flags_tmp
        = tsls_large_alloc((N + 1) * sizeof(*self->traceback_flags_tmp));
    /* Each node is recorded at most once in each part of a site's delta */
    self->recorder.entries
        = tsls_large_alloc((2 * N + 2) * sizeof(*self->recorder.entries));
    self->recorder.stamp = tsls_large_alloc((N + 1) * sizeof(*self->recorder.stamp));
    self->switch_cost = malloc((self->state.index->num_sites + 1) * sizeof(double));
    self->forced_cost = malloc((self->state.index->num_sites + 1) * sizeof(double));
    self->forced_source = malloc((self->state.index->num_sites + 1) * sizeof(tsk_id_t));
    self->match_cost = malloc((self->state.index->num_sites + 1) * sizeof(double));
    self->mismatch_cost = malloc((self->state.index->num_sites + 1) * sizeof(double));
    self->emission_base = malloc((self->state.index->num_sites + 1) * sizeof(double));
    self->stay_cost = malloc((self->state.index->num_sites + 1) * sizeof(double));
    self->ceiling = malloc((self->state.index->num_sites + 1) * sizeof(double));
    self->ceiling_pse = malloc((self->state.index->num_sites + 1) * sizeof(int32_t));
    self->ceiling_stack_site
        = malloc((self->state.index->num_sites + 1) * sizeof(int32_t));
    self->ceiling_stack_value
        = malloc((self->state.index->num_sites + 1) * sizeof(double));
    self->preorder = tsls_large_alloc((N + 1) * sizeof(*self->preorder));
    self->subtree_end = tsls_large_alloc((N + 1) * sizeof(*self->subtree_end));
    self->preorder_node = tsls_large_alloc((N + 1) * sizeof(*self->preorder_node));
    self->numbered = tsls_large_alloc((N + 1) * sizeof(*self->numbered));
    self->first_child = tsls_large_alloc((N + 1) * sizeof(*self->first_child));
    self->list_position = tsls_large_alloc((N + 1) * sizeof(*self->list_position));
    self->touched = tsls_large_alloc((N + 1) * sizeof(*self->touched));
    self->prev_touched = tsls_large_alloc((N + 1) * sizeof(*self->prev_touched));
    self->listed_bits = calloc(N / 64 + 2, sizeof(*self->listed_bits));
    self->range_offset
        = malloc((self->state.index->num_sites + 2) * sizeof(*self->range_offset));

    if (self->traceback == NULL || self->max_likelihood_node == NULL
        || self->values_tmp == NULL || self->traceback_flags_tmp == NULL
        || self->recorder.entries == NULL || self->recorder.stamp == NULL
        || self->switch_cost == NULL || self->match_cost == NULL
        || self->mismatch_cost == NULL || self->emission_base == NULL
        || self->stay_cost == NULL || self->ceiling == NULL || self->ceiling_pse == NULL
        || self->ceiling_stack_site == NULL || self->ceiling_stack_value == NULL
        || self->preorder == NULL || self->subtree_end == NULL
        || self->preorder_node == NULL || self->numbered == NULL
        || self->first_child == NULL || self->list_position == NULL
        || self->touched == NULL || self->prev_touched == NULL
        || self->listed_bits == NULL || self->range_offset == NULL
        || self->forced_cost == NULL || self->forced_source == NULL) {
        ret = TSLS_ERR_NO_MEMORY;
        goto out;
    }
    /* Alloc in blocks of at least 4MiB, and large enough to hold the
     * traceback delta for a site at which every node changes. */
    self->traceback_block_size
        = TSK_MAX(4 * 1024 * 1024, (2 * N + 2) * sizeof(tsls_traceback_entry_t));
    /* If the traceback allocator is using more than 2GiB of RAM free it, so
     * that other threads can use the memory */
    self->traceback_realloc_size = (size_t) 2 * 1024 * 1024 * 1024;
    if (tsls_blockalloc_init(&self->traceback_allocator, self->traceback_block_size)
        != 0) {
        ret = TSLS_ERR_NO_MEMORY;
        goto out;
    }
    memset(self->max_likelihood_node, 0xff,
        self->state.index->num_sites * sizeof(tsk_id_t));
    memset(self->preorder, 0xff, (N + 1) * sizeof(*self->preorder));
    memset(self->recorder.stamp, 0, (N + 1) * sizeof(*self->recorder.stamp));
    /* The child lists are kept in the arrays of the numbering, which
     * is not in use when they are */
    self->children.first = self->first_child;
    self->children.next = self->subtree_end;
    self->children.prev = self->preorder_node;
    self->recorder.current_stamp = 1;
    self->recorder.num_nodes = N;
out:
    return ret;
}

int
tsls_viterbi_free(tsls_viterbi_t *self)
{
    tsls_large_free_array(self->values_tmp, self->state.num_nodes);
    tsls_large_free_array(self->traceback_flags_tmp, self->state.num_nodes);
    tsls_large_free_array(self->recorder.entries, 2 * self->state.num_nodes + 1);
    tsls_large_free_array(self->recorder.stamp, self->state.num_nodes);
    tsls_safe_free(self->switch_cost);
    tsls_safe_free(self->forced_cost);
    tsls_safe_free(self->forced_source);
    tsls_safe_free(self->match_cost);
    tsls_safe_free(self->mismatch_cost);
    tsls_safe_free(self->emission_base);
    tsls_safe_free(self->stay_cost);
    tsls_safe_free(self->ceiling);
    tsls_safe_free(self->ceiling_pse);
    tsls_safe_free(self->ceiling_stack_site);
    tsls_safe_free(self->ceiling_stack_value);
    tsls_large_free_array(self->preorder, self->state.num_nodes);
    tsls_large_free_array(self->subtree_end, self->state.num_nodes);
    tsls_large_free_array(self->preorder_node, self->state.num_nodes);
    tsls_large_free_array(self->numbered, self->state.num_nodes);
    tsls_large_free_array(self->first_child, self->state.num_nodes);
    tsls_large_free_array(self->list_position, self->state.num_nodes);
    tsls_large_free_array(self->touched, self->state.num_nodes);
    tsls_large_free_array(self->prev_touched, self->state.num_nodes);
    tsls_safe_free(self->listed_bits);
    tsls_safe_free(self->range_offset);
    tsls_safe_free(self->ranges);
    tsls_safe_free(self->range_stack);
    tsls_safe_free(self->segment_start);
    tsls_safe_free(self->segment_allele);
    tsls_safe_free(self->max_likelihood_node);
    tsls_safe_free(self->traceback);
    tsls_blockalloc_free(&self->traceback_allocator);
    /* Last, as the sizes of the arrays above are the state's */
    tsls_state_free(&self->state);
    return 0;
}

/* Number a tree for sparse sites (see tsls_viterbi_number_tree) if at least
 * this many of its remaining sites could be sparse; 1 numbers every tree
 * with a site left after the first, and a value larger than the number of
 * sites numbers none, so that every site is dense. */
int
tsls_viterbi_set_sparse_min_sites(tsls_viterbi_t *self, int min_sites)
{
    int ret = 0;

    if (min_sites < 1) {
        ret = TSLS_ERR_BAD_PARAM_VALUE;
        goto out;
    }
    self->sparse_min_sites = min_sites;
out:
    return ret;
}

/* What Viterbi keeps of the nodes that have left the tree (see
 * tsls_state_update_tree) in the conserving model: the first of the least
 * cost, if it is alive. */
static inline void
tsls_viterbi_best_left_node(tsls_viterbi_t *self, int num_left)
{
    const tsls_likelihood_t *restrict L = self->state.likelihood;
    const tsk_id_t *restrict left = self->state.likelihood_nodes_tmp;
    tsk_id_t u;
    double cost;
    int k;

    for (k = 0; k < num_left; k++) {
        u = left[k];
        /* A dead node costs at least the next site's ceiling less
         * its forced cost, so it cannot lower the ceiling, and
         * its cost here need not be its own (see
         * tsls_viterbi_process_site_dense) */
        cost = tsls_viterbi_deferred_cost(self, L[u].value, L[u].site);
        if (cost < self->left_cost && cost < self->dead_cost) {
            self->left_cost = cost;
            self->left_node = u;
        }
    }
}

/* As tsls_state_insert_mutation_likelihoods for Viterbi: each node inserted
 * takes the cost and site of the node it inherits from, which is recorded
 * as its state before the site (when it is not listed). */
static void
tsls_viterbi_insert_mutation_costs(tsls_viterbi_t *self, const tsk_id_t site)
{
    tsls_likelihood_t *restrict L = self->state.likelihood;
    const tsls_node_t *restrict tree = self->state.tree;
    const tsls_index_t *index = self->state.index;
    const tsk_size_t stop = index->site_mutations_offset[site + 1];
    tsk_size_t j;
    tsk_id_t a, node;

    for (j = index->site_mutations_offset[site]; j < stop; j++) {
        node = index->mutation_node[j];
        if (L[node].value == NULL_LIKELIHOOD) {
            /* Walk from the parent, so that the node's own cache (if any)
             * is seen when it's marked (see tsls_state_mark_listed) */
            a = tsls_state_find_listed(&self->state, tree[node].parent);
            tsls_recorder_record_state(
                &self->recorder, node, false, L[a].value, L[a].site);
            tsls_state_add_likelihood(&self->state, node, L[a].value);
            L[node].site = L[a].site;
            L[node].current = L[a].current;
        }
    }
}

/* Set the ancestor of every node in the likelihood list to its nearest
 * proper ancestor with a likelihood (NULL_NODE for a root). The walks are
 * cached (tsls_state_find_listed), so the cost is the size of the union of
 * the paths not already cached, up to the nearest nodes with likelihoods,
 * which are much shorter than the paths up to a mutation or root. */
static void
tsls_viterbi_set_listed_ancestors(tsls_viterbi_t *self)
{
    tsls_likelihood_t *restrict L = self->state.likelihood;
    const tsls_node_t *restrict tree = self->state.tree;
    const tsk_id_t *restrict L_nodes = self->state.likelihood_nodes;
    const int num_likelihood_nodes = self->state.num_likelihood_nodes;
    tsk_id_t u, p;
    int j;

    for (j = 0; j < num_likelihood_nodes; j++) {
        u = L_nodes[j];
        p = tree[u].parent;
        L[u].ancestor
            = p == NULL_NODE ? NULL_NODE : tsls_state_find_listed(&self->state, p);
    }
}

/* Returns the allelic state of the node u with a likelihood, given that
 * every node in the likelihood list has its listed_ancestor set, and that
 * the nodes with mutations at the site have their allelic states set and
 * the roots are marked with ROOT_ALLELE. Because every node with a mutation
 * at the site has a likelihood (tsls_state_insert_mutation_likelihoods), a
 * node without a mutation has the state of its nearest ancestor with a
 * likelihood, so the walk goes up the list's own tree rather than the
 * whole tree. States found are memoised on the list nodes passed, as in
 * get_memoised_allelic_state. */
static ALWAYS_INLINE tsls_allele_t
get_listed_allelic_state(tsls_node_t *restrict tree, const tsls_likelihood_t *restrict L,
    tsk_id_t u, tsls_allele_t ancestral_state, tsk_id_t *restrict touched,
    int *num_touched)
{
    tsls_allele_t state;
    tsk_id_t v = u;
    int n = *num_touched;

    while (tree[v].allelic_state == TSK_NULL) {
        v = L[v].ancestor;
    }
    state = tree[v].allelic_state;
    while (u != v) {
        tree[u].allelic_state = state;
        touched[n] = u;
        n++;
        u = L[u].ancestor;
    }
    *num_touched = n;
    return likely(state != ROOT_ALLELE) ? state : ancestral_state;
}

/* Remove the Viterbi likelihoods that are equal to those of the nearest
 * ancestor with a likelihood, with the same recombination_required flag, so
 * that the traceback is unchanged (see tsls_state_coalesce_likelihoods). The
 * ancestor of every node in the list must be up to date. A node
 * whose ancestor is itself removed here had the same value and flag as that
 * ancestor, which had the same as its own ancestor, so the nodes are only
 * removed after all the comparisons. */
static void
tsls_viterbi_coalesce_listed_likelihoods(tsls_viterbi_t *self)
{
    tsls_likelihood_t *restrict L = self->state.likelihood;
    const tsls_node_t *restrict tree = self->state.tree;
    tsk_id_t *restrict L_nodes = self->state.likelihood_nodes;
    tsk_id_t *restrict removed = self->state.likelihood_nodes_tmp;
    const int old_num_likelihood_nodes = self->state.num_likelihood_nodes;
    int j, num_removed, num_likelihood_nodes;
    tsk_id_t u, a;

    num_removed = 0;
    num_likelihood_nodes = 0;
    for (j = 0; j < old_num_likelihood_nodes; j++) {
        u = L_nodes[j];
        a = L[u].ancestor;
        if (a != NULL_NODE
            && tsls_viterbi_equivalent_costs(self, L[u].current, L[a].current)
            && tree[u].recombination_required == tree[a].recombination_required) {
            removed[num_removed] = u;
            num_removed++;
        } else {
            L_nodes[num_likelihood_nodes] = u;
            num_likelihood_nodes++;
        }
    }
    for (j = 0; j < num_removed; j++) {
        u = removed[j];
        tsls_state_record(&self->state, &self->recorder, u);
        L[u].value = NULL_LIKELIHOOD;
        tsls_state_mark_unlisted(&self->state, u, L[u].ancestor);
    }
    self->state.num_likelihood_nodes = num_likelihood_nodes;
}

/* Store the changes recorded at this site as its traceback delta (see
 * tsls_traceback_delta_t), and start recording the next site's. */
static int WARN_UNUSED
tsls_viterbi_store_traceback(tsls_viterbi_t *self, const tsk_id_t site)
{
    int ret = 0;
    tsls_traceback_delta_t *restrict delta = &self->traceback[site];
    const tsls_likelihood_t *restrict L = self->state.likelihood;
    tsls_traceback_entry_t *restrict entries = self->recorder.entries;
    int j, size;

    uint32_t *restrict stamp = self->recorder.stamp;
    int num_transition;
    tsk_id_t u;

    /* A node that was unlisted before the transitions and is after the
     * site needs no entries, as the traceback only reads the states of
     * listed nodes: such as the root of a subtree moved by a transition,
     * given its inherited state there and then coalesced, or a mutation
     * node coalesced straight away. Such nodes with transition entries are
     * marked with stamp 0, which no part uses. */
    num_transition = 0;
    for (j = 0; j < self->recorder.num_transition; j++) {
        u = (tsk_id_t) (entries[j].node & ~TSLS_DELTA_LISTED);
        if (!(entries[j].node & TSLS_DELTA_LISTED) && L[u].value < 0) {
            stamp[u] = 0;
        } else {
            entries[num_transition] = entries[j];
            num_transition++;
        }
    }
    size = num_transition;
    for (j = self->recorder.num_transition; j < self->recorder.size; j++) {
        u = (tsk_id_t) (entries[j].node & ~TSLS_DELTA_LISTED);
        if (stamp[u] != 0
            && ((entries[j].node & TSLS_DELTA_LISTED) || L[u].value >= 0)) {
            entries[size] = entries[j];
            size++;
        }
    }
    delta->num_transition = num_transition;
    delta->size = size;
    delta->entries = NULL;
    if (size > 0) {
        delta->entries = tsls_blockalloc_get(&self->traceback_allocator,
            aligned_size((size_t) size * sizeof(tsls_traceback_entry_t)));
        if (delta->entries == NULL) {
            ret = TSLS_ERR_NO_MEMORY;
            goto out;
        }
        memcpy(delta->entries, self->recorder.entries,
            (size_t) size * sizeof(tsls_traceback_entry_t));
    }
    self->total_traceback_size += (size_t) self->state.num_likelihood_nodes;
    self->total_delta_size += (size_t) size;
    self->recorder.size = 0;
    self->recorder.num_transition = 0;
out:
    return ret;
}

/* Returns the ceiling of the site, the least cost of a switch into it:
 * from the best node of the last site or, in the conserving model, from
 * the best of the nodes that have left the tree since, whose switch is
 * forced and costs less. Sets the site's forced_source. */
static inline double
tsls_viterbi_site_ceiling(tsls_viterbi_t *self, tsk_id_t site)
{
    double ceiling = self->best_cost + self->switch_cost[site];
    double forced;

    self->forced_source[site] = NULL_NODE;
    if (self->left_node != NULL_NODE) {
        forced = self->left_cost + self->forced_cost[site];
        if (forced < ceiling) {
            ceiling = forced;
            self->forced_source[site] = self->left_node;
        }
    }
    return ceiling;
}

/* Push a site's ceiling onto the stack of ceilings, which are strictly
 * increasing back from the last site, and return the last earlier site
 * whose ceiling is strictly smaller (-1 if none). */
static inline int32_t
tsls_viterbi_push_ceiling(tsls_viterbi_t *self, tsk_id_t site, double ceiling)
{
    int k = self->ceiling_stack_size;
    int32_t pse;

    while (k > 0 && self->ceiling_stack_value[k - 1] >= ceiling) {
        k--;
    }
    pse = k > 0 ? self->ceiling_stack_site[k - 1] : -1;
    self->ceiling_stack_site[k] = site;
    self->ceiling_stack_value[k] = ceiling;
    self->ceiling_stack_size = k + 1;
    return pse;
}

static inline bool
tsls_viterbi_resolve_ties(const tsls_viterbi_t *self)
{
    return self->options.sample_ties || self->options.use_medoid;
}

/* Explicit tie resolution can stay at equality with the ceiling. Only costs
 * strictly above it are interchangeable for the next site. */
static inline double
tsls_viterbi_dead_cost(const tsls_viterbi_t *self, double ceiling)
{
    return tsls_viterbi_resolve_ties(self) ? nextafter(ceiling, INFINITY) : ceiling;
}

/* Process a dense Viterbi site, visiting every node with a value, in costs
 * (see docs/likelihood_model.md). With C* the best cost after the previous
 * site, each node's cost becomes
 *
 *     min(C, C* + switch_cost) + emission cost,
 *
 * and its recombination_required flag is C >= C* + switch_cost (the
 * ceiling, which in the conserving model can be lower still: see
 * tsls_viterbi_site_ceiling). Nodes whose cost is more than prune_cost above
 * the new best get the cost of the value DBL_MIN, floor_cost above it,
 * which also caps every cost. The changes are recorded for the traceback.
 * If skip_dead is true, nodes too costly to matter at the next site don't
 * change (see below), so the values stored are not all exact. */
static int WARN_UNUSED
tsls_viterbi_process_site_dense(tsls_viterbi_t *self, const tsk_id_t site,
    const tsls_allele_t state, bool skip_dead, tsls_compressed_matrix_t *output)
{
    tsls_likelihood_t *restrict L = self->state.likelihood;
    int ret = 0;
    const tsk_id_t *restrict L_nodes = self->state.likelihood_nodes;
    tsls_node_t *restrict tree = self->state.tree;
    const double ceiling = tsls_viterbi_site_ceiling(self, site);
    const double match_cost = self->match_cost[site];
    const double mismatch_cost = self->mismatch_cost[site];
    const tsls_allele_t ancestral_state = self->state.index->ancestral_state[site];
    tsk_id_t *restrict touched = self->state.likelihood_nodes_tmp;
    double *restrict new_cost = self->values_tmp;
    /* The recombination_required flag, plus 2 if the node mismatched */
    int8_t *restrict flag = self->traceback_flags_tmp;
    int num_touched = 0;
    double best, cost, prune_limit, floor, dead, matched;
    tsk_id_t u, best_node;
    tsls_allele_t allele;
    int j;

    self->ceiling[site] = ceiling;
    self->ceiling_pse[site] = tsls_viterbi_push_ceiling(self, site, ceiling);
    if (state != TSLS_MISSING_DATA) {
        tsls_viterbi_insert_mutation_costs(self, site);
    }
    tsls_state_set_allelic_state(&self->state, site);
    self->site_num_updated = (size_t) self->state.num_likelihood_nodes;
    /* Find the list's own tree, for the alleles and coalescing */
    tsls_viterbi_set_listed_ancestors(self);
    best = INFINITY;
    best_node = NULL_NODE;
    for (j = 0; j < self->state.num_likelihood_nodes; j++) {
        u = L_nodes[j];
        cost = L[u].current;
        flag[j] = cost >= ceiling;
        cost = TSK_MIN(cost, ceiling);
        if (state == TSLS_MISSING_DATA) {
            cost += match_cost;
        } else {
            allele = get_listed_allelic_state(
                tree, L, u, ancestral_state, touched, &num_touched);
            if (allele == state) {
                cost += match_cost;
            } else {
                cost += mismatch_cost;
                flag[j] = (int8_t) (flag[j] + 2);
            }
        }
        new_cost[j] = cost;
        if (cost < best) {
            best = cost;
            best_node = u;
        }
    }
    clear_touched_allelic_state(tree, touched, num_touched);
    tsls_state_unset_allelic_state(&self->state, site);

    if (best == INFINITY) {
        if (self->state.mismatch_probability[site] <= 0
            || self->state.mismatch_probability[site] >= 1) {
            ret = TSLS_ERR_MATCH_IMPOSSIBLE_EXTREME_MUTATION_PROBA;
        } else if (self->state.recombination_probability[site] == 0) {
            ret = TSLS_ERR_MATCH_IMPOSSIBLE_ZERO_RECOMB_PRECISION;
        } else {
            ret = TSLS_ERR_MATCH_IMPOSSIBLE;
        }
        goto out;
    }
    self->max_likelihood_node[site] = best_node;
    prune_limit = best + self->prune_cost;
    floor = best + self->floor_cost;
    /* A node is dead if it costs at least the next site's ceiling, dead,
     * whether or not it mismatches here: it then costs dead + its emission
     * at the next site, with the flag set, whatever its cost here, and
     * can't be the best here. So a dead node that mismatches can be given
     * the cost of matching, which saves changing it at both sites. (Only
     * when the cap, floor, is at least dead, and matching is free.) */
    dead = INFINITY;
    if (skip_dead && site + 1 < self->end_site && match_cost == 0
        && self->switch_cost[site + 1] > 0) {
        dead = tsls_viterbi_dead_cost(self, best + self->switch_cost[site + 1]);
        if (!(dead <= floor)) {
            dead = INFINITY;
        }
    }
    self->dead_cost = dead;
    for (j = 0; j < self->state.num_likelihood_nodes; j++) {
        u = L_nodes[j];
        cost = new_cost[j];
        /* The cost if the node matches, which its state gives already */
        matched = TSK_MIN(L[u].current, ceiling);
        if (flag[j] >= 2) {
            if (matched >= dead && matched > best) {
                cost = matched;
            }
            flag[j] = (int8_t) (flag[j] - 2);
        }
        if (cost > prune_limit) {
            cost = floor;
        }
        cost = TSK_MIN(cost, floor);
        tree[u].recombination_required = flag[j];
        /* The state gives the cost as the cost it last changed to,
         * lowered by any smaller ceiling since (see tsls_viterbi_run_traceback),
         * so it only changes if the node doesn't just match: a node can
         * also mismatch back to the same cost. */
        if (cost != matched) {
            tsls_state_record(&self->state, &self->recorder, u);
            L[u].value = cost;
            L[u].site = site;
        }
        L[u].current = cost;
    }
    /* Remove redundant nodes before storing the traceback, keeping those
     * whose recombination_required flag differs from the inherited one. */
    tsls_viterbi_coalesce_listed_likelihoods(self);
    if (output != NULL) {
        /* The first site of the run has the start in place of a
         * transition */
        ret = tsls_compressed_matrix_store_costs(output, site,
            exp(-((best - self->best_cost)
                  + (site == self->start_site ? self->start_cost : self->stay_cost[site])
                  + self->emission_base[site])),
            self->state.num_likelihood_nodes, L_nodes, L, tree, best);
        if (ret != 0) {
            goto out;
        }
    }
    self->best_cost = best;
    ret = tsls_viterbi_store_traceback(self, site);
out:
    return ret;
}

/*===================================================================
 * Sparse Viterbi sites
 *===================================================================
 */

/* Unset the current numbering (see tsls_viterbi_t). */
static void
tsls_viterbi_clear_numbering(tsls_viterbi_t *self)
{
    int32_t j;

    for (j = 0; j < self->num_numbered; j++) {
        self->preorder[self->numbered[j]] = -1;
    }
    memset(self->listed_bits, 0,
        ((size_t) self->num_numbered / 64 + 1) * sizeof(*self->listed_bits));
    self->num_numbered = 0;
    self->tree_numbered = false;
}

/* Add u and its ancestors to the nodes to be numbered, stopping at the
 * first that is already there (see tsls_viterbi_number_tree). */
static inline void
tsls_viterbi_add_root_path(tsls_viterbi_t *self, tsk_id_t u, int32_t *num_nodes)
{
    const tsls_node_t *restrict tree = self->state.tree;
    int32_t *restrict preorder = self->preorder;
    tsk_id_t *restrict nodes = self->numbered;
    tsk_id_t *restrict first_child = self->first_child;

    while (u != NULL_NODE && preorder[u] == -1) {
        preorder[u] = -2;
        first_child[u] = NULL_NODE;
        nodes[*num_nodes] = u;
        (*num_nodes)++;
        u = tree[u].parent;
    }
}

static inline void
tsls_viterbi_set_listed_bit(tsls_viterbi_t *self, tsk_id_t u)
{
    const int32_t x = self->preorder[u];

    self->listed_bits[x / 64] |= (uint64_t) 1 << (x % 64);
}

static inline void
tsls_viterbi_clear_listed_bit(tsls_viterbi_t *self, tsk_id_t u)
{
    const int32_t x = self->preorder[u];

    self->listed_bits[x / 64] &= ~((uint64_t) 1 << (x % 64));
}

/* Set the listed bits and list positions from the likelihood list. */
static void
tsls_viterbi_set_list_index(tsls_viterbi_t *self)
{
    const tsk_id_t *restrict L_nodes = self->state.likelihood_nodes;
    int j;

    memset(self->listed_bits, 0,
        ((size_t) self->num_numbered / 64 + 1) * sizeof(*self->listed_bits));
    for (j = 0; j < self->state.num_likelihood_nodes; j++) {
        tsls_viterbi_set_listed_bit(self, L_nodes[j]);
        self->list_position[L_nodes[j]] = j;
    }
}

static int
cmp_mutation_range(const void *a, const void *b)
{
    const tsls_mutation_range_t *x = (const tsls_mutation_range_t *) a;
    const tsls_mutation_range_t *y = (const tsls_mutation_range_t *) b;

    /* Outer ranges first: a range starts before those nested in it. Ranges
     * with the same start are mutations on the same node, later ones last. */
    if (x->start != y->start) {
        return x->start < y->start ? -1 : 1;
    }
    return (x->order > y->order) - (x->order < y->order);
}

/* Number the part of the current tree that sparse sites need, from the
 * first site of the tree's sites that remain, site, in preorder (see
 * tsls_viterbi_t), and sort each remaining site's mutation ranges.
 *
 * The sites need the positions of the listed nodes, of the nodes with
 * mutations at the remaining sites (the only nodes that join the list while
 * the tree is numbered), of the best node, and of the parents of these
 * nodes. Numbering the union of these nodes' paths to the root in preorder
 * gives the same order and ancestry for them as numbering the whole tree,
 * at a cost in proportion to the union rather than to all the nodes. */
static int WARN_UNUSED
tsls_viterbi_number_tree(tsls_viterbi_t *self, tsk_id_t site)
{
    int ret = 0;
    const tsls_index_t *index = self->state.index;
    const tsls_node_t *restrict tree = self->state.tree;
    int32_t *restrict preorder = self->preorder;
    int32_t *restrict subtree_end = self->subtree_end;
    tsk_id_t *restrict L_nodes = self->state.likelihood_nodes;
    tsk_id_t *restrict nodes = self->numbered;
    tsk_id_t *restrict first_child = self->first_child;
    /* The next sibling of each node, overwritten as the node is left */
    tsk_id_t *restrict next_sibling = subtree_end;
    tsk_id_t *restrict order = self->preorder_node;
    const tsk_size_t mutations_start = index->site_mutations_offset[site];
    const tsk_size_t mutations_stop = index->site_mutations_offset[self->tree_end_site];
    /* At least one, as a site's segments need room for the sentinel */
    const size_t max_ranges = mutations_stop - mutations_start + 1;
    const tsk_id_t best_node
        = site > 0 ? self->max_likelihood_node[site - 1] : NULL_NODE;
    tsls_mutation_range_t *ranges;
    tsk_id_t root, u, p, s, k_site;
    tsk_size_t i;
    int32_t num_nodes, j, k, num_ranges;
    void *tmp;

    tsls_viterbi_clear_numbering(self);
    if (max_ranges > self->max_ranges) {
        tmp = realloc(self->ranges, max_ranges * sizeof(*self->ranges));
        if (tmp == NULL) {
            ret = TSLS_ERR_NO_MEMORY;
            goto out;
        }
        self->ranges = tmp;
        tmp = realloc(self->range_stack, (max_ranges + 1) * sizeof(*self->range_stack));
        if (tmp == NULL) {
            ret = TSLS_ERR_NO_MEMORY;
            goto out;
        }
        self->range_stack = tmp;
        tmp = realloc(
            self->segment_start, (2 * max_ranges + 2) * sizeof(*self->segment_start));
        if (tmp == NULL) {
            ret = TSLS_ERR_NO_MEMORY;
            goto out;
        }
        self->segment_start = tmp;
        tmp = realloc(
            self->segment_allele, (2 * max_ranges + 2) * sizeof(*self->segment_allele));
        if (tmp == NULL) {
            ret = TSLS_ERR_NO_MEMORY;
            goto out;
        }
        self->segment_allele = tmp;
        self->max_ranges = max_ranges;
    }

    num_nodes = 0;
    for (j = 0; j < self->state.num_likelihood_nodes; j++) {
        tsls_viterbi_add_root_path(self, L_nodes[j], &num_nodes);
    }
    for (i = mutations_start; i < mutations_stop; i++) {
        u = index->mutation_node[i];
        if (tsls_state_in_tree(&self->state, u)) {
            tsls_viterbi_add_root_path(self, u, &num_nodes);
        }
    }
    if (best_node != NULL_NODE && tsls_state_in_tree(&self->state, best_node)) {
        tsls_viterbi_add_root_path(self, best_node, &num_nodes);
    }
    for (j = 0; j < num_nodes; j++) {
        u = nodes[j];
        p = tree[u].parent;
        if (p != NULL_NODE) {
            next_sibling[u] = first_child[p];
            first_child[p] = u;
        }
    }
    k = 0;
    for (j = 0; j < num_nodes; j++) {
        root = nodes[j];
        if (tree[root].parent != NULL_NODE) {
            continue;
        }
        u = root;
        while (true) {
            preorder[u] = k;
            order[k] = u;
            k++;
            if (first_child[u] != NULL_NODE) {
                u = first_child[u];
                continue;
            }
            /* Leave u and the ancestors whose last child it is */
            while (u != root && next_sibling[u] == NULL_NODE) {
                subtree_end[u] = k;
                u = tree[u].parent;
            }
            if (u == root) {
                subtree_end[u] = k;
                break;
            }
            s = next_sibling[u];
            subtree_end[u] = k;
            u = s;
        }
    }
    assert(k == num_nodes);
    self->num_numbered = k;
    self->tree_numbered = true;
    tsls_viterbi_set_list_index(self);

    /* The mutation ranges of each remaining site, sorted */
    ranges = self->ranges;
    num_ranges = 0;
    for (k_site = site; k_site < self->tree_end_site; k_site++) {
        self->range_offset[k_site] = num_ranges;
        for (i = index->site_mutations_offset[k_site];
            i < index->site_mutations_offset[k_site + 1]; i++) {
            u = index->mutation_node[i];
            if (preorder[u] >= 0) {
                ranges[num_ranges].start = preorder[u];
                ranges[num_ranges].end = subtree_end[u];
                ranges[num_ranges].order = (int32_t) i;
                ranges[num_ranges].state = index->mutation_derived_state[i];
                num_ranges++;
            }
        }
        qsort(ranges + self->range_offset[k_site],
            (size_t) (num_ranges - self->range_offset[k_site]), sizeof(*ranges),
            cmp_mutation_range);
    }
    self->range_offset[self->tree_end_site] = num_ranges;
    self->compact_size = self->state.num_likelihood_nodes;
    self->num_prev_touched = 0;
out:
    return ret;
}

static inline int
tsls_viterbi_add_segment(tsls_viterbi_t *self, int num, int32_t x, tsls_allele_t allele)
{
    if (num > 0 && self->segment_start[num - 1] == x) {
        self->segment_allele[num - 1] = allele;
    } else if (num == 0 || self->segment_allele[num - 1] != allele) {
        self->segment_start[num] = x;
        self->segment_allele[num] = allele;
        num++;
    }
    return num;
}

/* Find the alleles of the numbered positions at a site of the numbered
 * tree, as segments: segment k is [segment_start[k], segment_start[k + 1])
 * with segment_start[num] = num_numbered, all with segment_allele[k].
 * Returns the number of segments. */
static int
tsls_viterbi_site_segments(tsls_viterbi_t *self, tsk_id_t site)
{
    const tsls_mutation_range_t *restrict ranges = self->ranges;
    const int32_t stop = self->range_offset[site + 1];
    const tsls_allele_t ancestral_state = self->state.index->ancestral_state[site];
    int32_t *restrict stack = self->range_stack;
    int32_t j, r;
    int top, num;

    num = tsls_viterbi_add_segment(self, 0, 0, ancestral_state);
    top = 0;
    for (j = self->range_offset[site]; j < stop; j++) {
        while (top > 0 && ranges[stack[top - 1]].end <= ranges[j].start) {
            top--;
            r = stack[top];
            num = tsls_viterbi_add_segment(self, num, ranges[r].end,
                top > 0 ? ranges[stack[top - 1]].state : ancestral_state);
        }
        stack[top] = j;
        top++;
        num = tsls_viterbi_add_segment(self, num, ranges[j].start, ranges[j].state);
    }
    while (top > 0) {
        top--;
        r = stack[top];
        num = tsls_viterbi_add_segment(self, num, ranges[r].end,
            top > 0 ? ranges[stack[top - 1]].state : ancestral_state);
    }
    /* A segment starting at the end is empty */
    if (self->segment_start[num - 1] == self->num_numbered && num > 1) {
        num--;
    }
    self->segment_start[num] = self->num_numbered;
    return num;
}

/* Returns the allele at the numbered position x, given the site's
 * segments. */
static inline tsls_allele_t
tsls_viterbi_segment_allele(const tsls_viterbi_t *self, int num_segments, int32_t x)
{
    const int32_t *restrict start = self->segment_start;
    int lo = 0;
    int hi = num_segments;
    int mid;

    /* The last segment starting at or before x */
    while (hi - lo > 1) {
        mid = lo + (hi - lo) / 2;
        if (start[mid] <= x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return self->segment_allele[lo];
}

/* Bring every listed node's cached current cost up to date. */
static void
tsls_viterbi_refresh_currents(tsls_viterbi_t *self)
{
    tsls_likelihood_t *restrict L = self->state.likelihood;
    const tsk_id_t *restrict L_nodes = self->state.likelihood_nodes;
    int j;

    for (j = 0; j < self->state.num_likelihood_nodes; j++) {
        L[L_nodes[j]].current
            = tsls_viterbi_deferred_cost(self, L[L_nodes[j]].value, L[L_nodes[j]].site);
    }
    self->currents_stale = false;
}

/* Returns whether u's recombination flag at site is set: whether its cost
 * after the previous site was at least the site's ceiling (see
 * tsls_viterbi_run_traceback). For a node touched at the site, the flag was
 * computed then. */
static inline bool
tsls_viterbi_flag_at(const tsls_viterbi_t *self, tsk_id_t u, tsk_id_t site)
{
    const tsls_likelihood_t *L = &self->state.likelihood[u];

    if (L->site == site) {
        return self->state.tree[u].recombination_required;
    }
    return L->value >= self->ceiling[site] && self->ceiling_pse[site] <= L->site;
}

/* Remove u from the list of a numbered tree, given its nearest listed
 * ancestor. */
static void
tsls_viterbi_unlist_numbered(tsls_viterbi_t *self, tsk_id_t u, tsk_id_t ancestor)
{
    tsk_id_t *restrict L_nodes = self->state.likelihood_nodes;
    const int j = self->list_position[u];
    const tsk_id_t last = L_nodes[self->state.num_likelihood_nodes - 1];

    tsls_state_record(&self->state, &self->recorder, u);
    L_nodes[j] = last;
    self->list_position[last] = j;
    self->state.num_likelihood_nodes--;
    self->state.likelihood[u].value = NULL_LIKELIHOOD;
    tsls_state_mark_unlisted(&self->state, u, ancestor);
    tsls_viterbi_clear_listed_bit(self, u);
}

/* Remove the nodes among the specified ones that have the same cost and
 * flag at the site as their nearest listed ancestor. */
static void
tsls_viterbi_coalesce_nodes(
    tsls_viterbi_t *self, tsk_id_t site, const tsk_id_t *restrict nodes, int num_nodes)
{
    const tsls_likelihood_t *restrict L = self->state.likelihood;
    const tsls_node_t *restrict tree = self->state.tree;
    tsk_id_t u, a;
    int j;

    for (j = 0; j < num_nodes; j++) {
        u = nodes[j];
        if (L[u].value < 0 || tree[u].parent == NULL_NODE) {
            continue;
        }
        a = tsls_state_find_listed(&self->state, tree[u].parent);
        if (tsls_viterbi_equivalent_costs(self,
                tsls_viterbi_deferred_cost(self, L[u].value, L[u].site),
                tsls_viterbi_deferred_cost(self, L[a].value, L[a].site))
            && tsls_viterbi_flag_at(self, u, site)
                   == tsls_viterbi_flag_at(self, a, site)) {
            tsls_viterbi_unlist_numbered(self, u, a);
        }
    }
}

/* Remove every listed node with the same cost and flag at the site as its
 * nearest listed ancestor, in a preorder sweep of the listed bits with a
 * stack of the listed ancestors. */
static void
tsls_viterbi_compact_numbered(tsls_viterbi_t *self, tsk_id_t site)
{
    const tsls_likelihood_t *restrict L = self->state.likelihood;
    const int32_t *restrict preorder = self->preorder;
    const int32_t *restrict subtree_end = self->subtree_end;
    const tsk_id_t *restrict order = self->preorder_node;
    tsk_id_t *restrict stack = self->touched;
    const int32_t num_words = self->num_numbered / 64 + 1;
    uint64_t bits;
    int32_t w, x;
    int top = 0;
    tsk_id_t u, a;

    for (w = 0; w < num_words; w++) {
        bits = self->listed_bits[w];
        while (bits != 0) {
            x = w * 64 + count_trailing_zeros(bits);
            bits &= bits - 1;
            u = order[x];
            while (top > 0 && subtree_end[stack[top - 1]] <= x) {
                top--;
            }
            if (top > 0) {
                /* The walk finds the same ancestor, but also caches the path
                 * to it, which a node's link to its ancestor relies on:
                 * listing a node on a cached path clears the caches. */
                a = tsls_state_find_listed(&self->state, self->state.tree[u].parent);
                assert(a == stack[top - 1]);
                if (tsls_viterbi_equivalent_costs(self,
                        tsls_viterbi_deferred_cost(self, L[u].value, L[u].site),
                        tsls_viterbi_deferred_cost(self, L[a].value, L[a].site))
                    && tsls_viterbi_flag_at(self, u, site)
                           == tsls_viterbi_flag_at(self, a, site)) {
                    tsls_viterbi_unlist_numbered(self, u, a);
                    continue;
                }
            }
            stack[top] = u;
            top++;
        }
    }
    (void) preorder;
    self->compact_size = self->state.num_likelihood_nodes;
}

/* Process a sparse Viterbi site of a numbered tree, updating only the listed
 * nodes that mismatch, if the best node matches; otherwise, or if matching
 * isn't free, the site is dense. Returns 1 if the site was processed here
 * and 0 if it must be processed densely.
 *
 * A node's state gives its cost as the cost it last changed to, lowered by
 * any smaller ceiling since, which is its cost if it matches (see
 * tsls_viterbi_process_site_dense). If the best node matches, the best
 * cost is the same as at the previous site: its cost is at most the
 * ceiling, and the costs of the other nodes can only rise. So only the
 * mismatching nodes change: those in the segments of the site's mutation
 * ranges with alleles other than the query's. A node with a mutation at the
 * site whose match differs from its parent's gets its own state first, as a
 * copy of the state it inherits. The touched nodes are coalesced at this
 * site and the next, and the whole list when it has grown enough. */
static int WARN_UNUSED
tsls_viterbi_process_site_sparse(
    tsls_viterbi_t *self, tsk_id_t site, tsls_allele_t state)
{
    int ret = 0;
    tsls_likelihood_t *restrict L = self->state.likelihood;
    tsls_node_t *restrict tree = self->state.tree;
    const tsls_index_t *index = self->state.index;
    const int32_t *restrict preorder = self->preorder;
    const tsk_id_t *restrict order = self->preorder_node;
    const tsk_id_t best_node
        = site > 0 ? self->max_likelihood_node[site - 1] : NULL_NODE;
    const double best = self->best_cost;
    const double ceiling = tsls_viterbi_site_ceiling(self, site);
    const double mismatch_cost = self->mismatch_cost[site];
    const double prune_limit = best + self->prune_cost;
    const double floor = best + self->floor_cost;
    const tsk_size_t mutations_stop = index->site_mutations_offset[site + 1];
    tsk_id_t *tmp;
    tsk_id_t u, m, a;
    tsk_size_t i;
    double dead, matched, cost;
    int32_t x0, x1, w, x;
    uint64_t bits, mask;
    int num_segments, k;

    if (best_node == NULL_NODE || preorder[best_node] < 0
        || self->match_cost[site] != 0) {
        goto out;
    }
    if (L[best_node].value == INFINITY) {
        /* The best node has left the tree and entered it again since the
         * last site (see tsls_state_insert_edge), so it is no longer the
         * best: another node is, which the dense site finds */
        goto out;
    }
    if (state != TSLS_MISSING_DATA) {
        num_segments = tsls_viterbi_site_segments(self, site);
        if (tsls_viterbi_segment_allele(self, num_segments, preorder[best_node])
            != state) {
            goto out;
        }
    } else {
        num_segments = 0;
    }
    self->ceiling[site] = ceiling;
    self->ceiling_pse[site] = tsls_viterbi_push_ceiling(self, site, ceiling);
    self->max_likelihood_node[site] = best_node;
    self->num_touched = 0;
    dead = INFINITY;
    /* Trees are only numbered when dead nodes are skipped (see tsls_viterbi_run) */
    if (site + 1 < self->end_site && self->switch_cost[site + 1] > 0) {
        dead = tsls_viterbi_dead_cost(self, best + self->switch_cost[site + 1]);
        if (!(dead <= floor)) {
            dead = INFINITY;
        }
    }
    self->dead_cost = dead;
    if (state != TSLS_MISSING_DATA) {
        /* Mutation nodes whose match differs from their parent's */
        for (i = index->site_mutations_offset[site]; i < mutations_stop; i++) {
            m = index->mutation_node[i];
            if (preorder[m] < 0 || L[m].value >= 0) {
                continue;
            }
            /* m is in the tree and has no likelihood, so it isn't a root */
            if ((tsls_viterbi_segment_allele(self, num_segments, preorder[m]) == state)
                != (tsls_viterbi_segment_allele(
                        self, num_segments, preorder[tree[m].parent])
                    == state)) {
                a = tsls_state_find_listed(&self->state, tree[m].parent);
                if (tsls_viterbi_deferred_cost(self, L[a].value, L[a].site) >= dead) {
                    /* m's region is dead whether it mismatches or not (see
                     * tsls_viterbi_equivalent_costs), so it needs no state */
                    continue;
                }
                tsls_recorder_record_state(
                    &self->recorder, m, false, L[a].value, L[a].site);
                self->list_position[m] = self->state.num_likelihood_nodes;
                tsls_state_add_likelihood(&self->state, m, L[a].value);
                L[m].site = L[a].site;
                tsls_viterbi_set_listed_bit(self, m);
            }
        }
        /* The listed nodes in mismatching segments */
        for (k = 0; k < num_segments; k++) {
            if (self->segment_allele[k] == state) {
                continue;
            }
            x0 = self->segment_start[k];
            x1 = self->segment_start[k + 1];
            for (w = x0 / 64; w <= (x1 - 1) / 64; w++) {
                bits = self->listed_bits[w];
                if (w == x0 / 64) {
                    bits &= ~(uint64_t) 0 << (x0 % 64);
                }
                if (w == (x1 - 1) / 64 && x1 % 64 != 0) {
                    mask = ((uint64_t) 1 << (x1 % 64)) - 1;
                    bits &= mask;
                }
                while (bits != 0) {
                    x = w * 64 + count_trailing_zeros(bits);
                    bits &= bits - 1;
                    u = order[x];
                    matched = tsls_viterbi_deferred_cost(self, L[u].value, L[u].site);
                    if (matched >= dead && matched > best) {
                        /* Dead: the matching cost serves (see
                         * tsls_viterbi_process_site_dense) */
                        continue;
                    }
                    tree[u].recombination_required
                        = L[u].value >= ceiling && self->ceiling_pse[site] <= L[u].site;
                    cost = matched + mismatch_cost;
                    if (cost > prune_limit) {
                        cost = floor;
                    }
                    cost = TSK_MIN(cost, floor);
                    tsls_state_record(&self->state, &self->recorder, u);
                    L[u].value = cost;
                    L[u].site = site;
                    L[u].current = cost;
                    self->touched[self->num_touched] = u;
                    self->num_touched++;
                }
            }
        }
    }
    self->site_num_updated = (size_t) self->num_touched;
    tsls_viterbi_coalesce_nodes(self, site, self->touched, self->num_touched);
    tsls_viterbi_coalesce_nodes(self, site, self->prev_touched, self->num_prev_touched);
    tmp = self->prev_touched;
    self->prev_touched = self->touched;
    self->touched = tmp;
    self->num_prev_touched = self->num_touched;
    if (self->state.num_likelihood_nodes
        > self->compact_size + self->compact_size / 2 + 16) {
        tsls_viterbi_compact_numbered(self, site);
        self->num_prev_touched = 0;
    }
    self->currents_stale = true;
    self->num_sparse_sites++;
    ret = tsls_viterbi_store_traceback(self, site);
    if (ret == 0) {
        ret = 1;
    }
out:
    return ret;
}

/*===================================================================
 * Viterbi runs and the traceback
 *===================================================================
 */

/* Move Viterbi's tree to the position of tp, which is the next tree's. It
 * is out of line to keep the loops over the edges apart from the loop over
 * the sites, which has many more values to keep in registers. */
static NOINLINE void
tsls_viterbi_update_tree(tsls_viterbi_t *self, const tsk_tree_position_t *tp,
    const tsls_likelihood_t *entering, bool track_left)
{
    int num_left;

    num_left = tsls_state_update_tree(
        &self->state, tp, entering, &self->recorder, NULL, NULL);
    if (track_left) {
        tsls_viterbi_best_left_node(self, num_left);
    }
    tsls_state_remove_left_nodes(&self->state, num_left, &self->recorder);
}

/* The forward pass of Viterbi over the sites [start, end). */
static int WARN_UNUSED
tsls_viterbi_run_sites(tsls_viterbi_t *self, tsk_id_t start, tsk_id_t end,
    const tsls_allele_t *haplotype, tsls_compressed_matrix_t *output)
{
    int ret = 0;
    tsk_tree_position_t tp;
    const double *restrict position = self->state.index->sites_position;
    const double prune = self->options.prune_threshold;
    /* Values are exact at every site only if they are output */
    const bool skip_dead = output == NULL;
    /* In the conserving model, we keep the best of the nodes that leave
     * the tree before a site */
    const bool track_left = tsls_model_is_conserving(self->state.model);
    /* The values of the roots of the first tree, and of a node that enters
     * the tree: one that can only be reached by a recombination */
    tsls_likelihood_t root, entering;
    tsk_id_t site;
    int handled;
    bool valid, new_tree;

    tsk_tree_position_init(&tp, self->state.index->tree_sequence, 0);
    self->left_cost = INFINITY;
    self->left_node = NULL_NODE;
    self->stats_num_sites = 0;
    self->stats_total_values = 0;
    self->stats_max_values = 0;
    self->stats_total_updated = 0;
    ret = check_haplotype(self->state.index, haplotype, start, end);
    if (ret != 0) {
        goto out;
    }
    /* Viterbi costs start at 0 as of the site before the first, and a node
     * is pruned if its value relative to the best is below prune (see
     * tsls_viterbi_process_site_dense) */
    self->last_site = start - 1;
    self->start_site = start;
    self->end_site = end;
    tsls_viterbi_compute_costs(self, start, end);
    self->best_cost = 0;
    self->dead_cost = INFINITY;
    self->ceiling_stack_size = 0;
    self->recorder.size = 0;
    self->recorder.num_transition = 0;
    self->prune_cost = prune > 0 ? -log(prune) : INFINITY;
    self->floor_cost = -log(DBL_MIN);
    tsls_recorder_next_stamp(&self->recorder);
    root.value = 0;
    root.ancestor = NULL_NODE;
    root.site = self->last_site;
    root.current = root.value;
    entering.value = INFINITY;
    entering.ancestor = NULL_NODE;
    entering.current = entering.value;
    /* The numbering is of a tree of the last run */
    tsls_viterbi_clear_numbering(self);
    self->currents_stale = false;
    ret = tsls_state_init(&self->state, &tp, position[start], &root, NULL, NULL);
    if (ret != 0) {
        goto out;
    }
    new_tree = true;

    for (site = start; site < end; site++) {
        while (!(
            tp.interval.left <= position[site] && position[site] < tp.interval.right)) {
            valid = tsk_tree_position_next(&tp);
            assert(valid);
            (void) valid;
            /* As of the last site */
            entering.site = self->last_site;
            tsls_viterbi_update_tree(self, &tp, &entering, track_left);
            /* The numbering is for one tree (see tsls_viterbi_number_tree) */
            self->tree_numbered = false;
            new_tree = true;
        }
        if (self->state.flags & TSLS_EXTENDED_CHECKS) {
            tsls_state_check(&self->state);
            tsls_viterbi_check_costs(self);
        }
        if (skip_dead && new_tree) {
            /* Scan forward rather than binary search: trees often
             * span only a site or two, so the scans add up to a pass
             * over the sites. */
            self->tree_end_site = site + 1;
            while (self->tree_end_site < end
                   && position[self->tree_end_site] < tp.interval.right) {
                self->tree_end_site++;
            }
            if (self->tree_end_site - site >= self->sparse_min_sites) {
                ret = tsls_viterbi_number_tree(self, site);
                if (ret != 0) {
                    goto out;
                }
            }
        }
        new_tree = false;
        /* The changes from here on are the site's own */
        self->recorder.num_transition = self->recorder.size;
        tsls_recorder_next_stamp(&self->recorder);
        handled = 0;
        if (self->tree_numbered) {
            handled = tsls_viterbi_process_site_sparse(self, site, haplotype[site]);
        }
        if (handled < 0) {
            ret = handled;
        } else if (handled == 0) {
            if (self->currents_stale) {
                tsls_viterbi_refresh_currents(self);
            }
            ret = tsls_viterbi_process_site_dense(
                self, site, haplotype[site], skip_dead, output);
            if (ret == 0 && self->tree_numbered) {
                tsls_viterbi_set_list_index(self);
                self->num_prev_touched = 0;
            }
        }
        tsls_recorder_next_stamp(&self->recorder);
        self->left_cost = INFINITY;
        self->left_node = NULL_NODE;
        if (ret != 0) {
            goto out;
        }
        self->last_site = site;
        self->stats_num_sites++;
        self->stats_total_values += (size_t) self->state.num_likelihood_nodes;
        self->stats_max_values
            = TSK_MAX(self->stats_max_values, (size_t) self->state.num_likelihood_nodes);
        self->stats_total_updated += self->site_num_updated;
    }
out:
    tsk_tree_position_free(&tp);
    return ret;
}

/* Undo the entries [start, stop) of a site's traceback delta, restoring
 * the nodes' costs and sites, and their membership of the list in the
 * traceback_flag (1 if listed, -1 if not). */
static inline void
tsls_viterbi_undo_traceback_entries(tsls_viterbi_t *self,
    const tsls_traceback_delta_t *delta, int start, int stop, tsls_node_t *restrict tree)
{
    tsls_likelihood_t *restrict L = self->state.likelihood;
    const tsls_traceback_entry_t *restrict entries = delta->entries;
    tsk_id_t u;
    int j;

    for (j = start; j < stop; j++) {
        u = (tsk_id_t) (entries[j].node & ~TSLS_DELTA_LISTED);
        L[u].value = entries[j].cost;
        L[u].site = entries[j].site;
        tree[u].traceback_flag = (entries[j].node & TSLS_DELTA_LISTED) ? 1 : -1;
    }
}

/* Children are needed when resolving ties inside compressed regions. */
static inline tsls_children_t *
tsls_viterbi_traceback_children(tsls_viterbi_t *self)
{
    return tsls_viterbi_resolve_ties(self) ? &self->children : NULL;
}

/* Returns the cost of emitting state at the site from a node with the
 * specified allele. */
static inline double
tsls_viterbi_emission_cost(
    const tsls_viterbi_t *self, tsk_id_t site, tsls_allele_t state, tsls_allele_t allele)
{
    return state == TSLS_MISSING_DATA || allele == state ? self->match_cost[site]
                                                         : self->mismatch_cost[site];
}

/* Returns whether two costs of a path are the same. The costs of the two
 * positions of a breakpoint are sums of different terms when the rates
 * differ between the sites, each rounded on its own, so two that are equal
 * can differ in the last places: they are taken to be the same when they
 * differ by at most TSLS_TIE_TOLERANCE, in proportion to their size if
 * that is more than 1. A difference of costs is the log of a ratio of
 * likelihoods, so this is likelihoods that differ by one part in 10^12. An
 * infinite cost is the same as another infinite cost only. */
#define TSLS_TIE_TOLERANCE 1e-12

static inline bool
tsls_viterbi_same_cost(double x, double y)
{
    return x == y
           || fabs(x - y) <= TSLS_TIE_TOLERANCE * TSK_MAX(1, TSK_MIN(fabs(x), fabs(y)));
}

/* Keep the enumerable list in sync with the flag while restoring a delta.
 * The usual traceback only needs the flag. */
static inline void
tsls_viterbi_restore_entries(tsls_viterbi_t *self, const tsls_traceback_delta_t *delta,
    int start, int stop, tsls_node_t *tree)
{
    int j, pos;
    tsk_id_t u, last;
    if (tsls_viterbi_resolve_ties(self)) {
        for (j = start; j < stop; j++) {
            const uint32_t node = delta->entries[j].node;
            u = (tsk_id_t) (node & ~TSLS_DELTA_LISTED);
            if ((node & TSLS_DELTA_LISTED) && tree[u].traceback_flag < 0) {
                self->list_position[u] = self->state.num_likelihood_nodes;
                self->state.likelihood_nodes[self->state.num_likelihood_nodes++] = u;
            } else if (!(node & TSLS_DELTA_LISTED) && tree[u].traceback_flag > 0) {
                pos = self->list_position[u];
                last = self->state.likelihood_nodes[--self->state.num_likelihood_nodes];
                self->state.likelihood_nodes[pos] = last;
                self->list_position[last] = pos;
            }
        }
    }
    tsls_viterbi_undo_traceback_entries(self, delta, start, stop, tree);
}

static inline double
tsls_viterbi_traceback_cost(const tsls_viterbi_t *self, tsk_id_t u, tsk_id_t site)
{
    const tsls_likelihood_t *L = &self->state.likelihood[u];
    double cost = L->value;
    while (site > L->site) {
        cost = TSK_MIN(cost, self->ceiling[site]);
        site = self->ceiling_pse[site];
    }
    return cost;
}

/* Choose the tied candidate minimising the sum of edge distances to all
 * tied candidates. Join roots through the virtual root. Work and time are
 * linear in the union of paths from the candidates to the virtual root.
 * The 64-bit sums are bounded by the square of the number of nodes. */
static tsk_id_t
tsls_viterbi_medoid(
    tsls_viterbi_t *self, const tsk_id_t *candidates, size_t count, int64_t *work)
{
    const tsls_node_t *tree = self->state.tree;
    const tsk_id_t root = (tsk_id_t) self->state.num_nodes;
    tsk_id_t *order = self->touched;
    tsk_id_t u, best = candidates[0];
    size_t i, n = 0, top;

    /* List parents before children, marking each node once. Use the far
     * end of the same array as a stack for the current unvisited path. */
    for (i = 0; i < count; i++) {
        top = self->state.num_nodes;
        for (u = candidates[i]; u != root && work[u] == 0; u = tree[u].parent) {
            work[u] = 1;
            order[--top] = u;
        }
        while (top < self->state.num_nodes) {
            order[n++] = order[top++];
        }
    }
    /* Count candidates in each subtree, including internal candidates. */
    for (i = 0; i < n; i++) {
        work[order[i]] = 0;
    }
    for (i = 0; i < count; i++) {
        work[candidates[i]] = 1;
    }
    for (i = n; i > 0; i--) {
        u = order[i - 1];
        work[tree[u].parent] += work[u];
    }
    /* Relative to the parent we move one step closer to each candidate
     * below u and one step farther from all others. */
    work[root] = 0;
    for (i = 0; i < n; i++) {
        u = order[i];
        work[u] = work[tree[u].parent] + (int64_t) count - 2 * work[u];
    }
    for (i = 1; i < count; i++) {
        u = candidates[i];
        if (work[u] < work[best] || (work[u] == work[best] && u < best)) {
            best = u;
        }
    }
    for (i = 0; i < n; i++) {
        work[order[i]] = 0;
    }
    return best;
}

/* Choose at the right endpoint or before a possible switch. On input, stay is
 * the current copying node (null at the endpoint). Clear it if that node
 * disappears between the two sites, since copying it again requires a switch. */
static tsk_id_t
tsls_viterbi_traceback_choose_node(tsls_viterbi_t *self, tsk_tree_position_t *tp,
    tsk_id_t site, tsk_id_t *stay, uint64_t *rng, int64_t *work)
{
    tsk_id_t medoid = NULL_NODE;
    const bool at_end = *stay == NULL_NODE;
    const bool crossing
        = !at_end && self->state.index->sites_position[site] < tp->interval.left;
    const bool check_forced = crossing && tsls_model_is_conserving(self->state.model);
    const tsk_id_t gap_site = check_forced ? site + 1 : 0;
    /* The sites of the gaps are kept in prev_touched, which the forward
     * pass has finished with */
    tsk_id_t *gap = check_forced ? self->prev_touched : NULL;
    tsls_children_t *children = &self->children;
    const double weight = at_end ? 0 : self->switch_cost[site + 1];
    const double target = at_end ? self->best_cost : self->ceiling[site + 1];
    const double x = self->state.index->sites_position[site];
    tsk_id_t *candidates = self->state.likelihood_nodes_tmp;
    tsk_id_t *stack = self->touched;
    tsk_id_t u, child, a;
    bool ordinary, forced, left;
    double cost;
    size_t count = 0;
    int j, top = 0, steps = 0;

    while (x < tp->interval.left) {
        tsls_state_traceback_step(
            &self->state, tp, TSK_DIR_REVERSE, children, gap, gap_site);
        steps++;
        if (*stay != NULL_NODE && !tsls_state_traceback_in_tree(&self->state, *stay)) {
            *stay = NULL_NODE;
        }
    }
    for (j = 0; j < self->state.num_likelihood_nodes; j++) {
        u = self->state.likelihood_nodes[j];
        cost = tsls_viterbi_traceback_cost(self, u, site);
        ordinary = cost + weight == target;
        forced = check_forced && cost + self->forced_cost[site + 1] == target;
        if (ordinary || forced) {
            /* Each listed node starts its own region of equal scores.
             * A gap changes the transition weight of an individual node. */
            stack[top++] = u;
            while (top > 0) {
                u = stack[--top];
                left = check_forced && gap[u] == gap_site;
                if (left ? forced : ordinary) {
                    candidates[count++] = u;
                }
                for (child = children->first[u]; child != NULL_NODE;
                    child = children->next[child]) {
                    if (self->state.tree[child].traceback_flag < 0) {
                        stack[top++] = child;
                    }
                }
            }
        }
    }
    if (*stay != NULL_NODE) {
        a = *stay;
        while (self->state.tree[a].traceback_flag < 0) {
            a = self->state.tree[a].parent;
        }
        cost = tsls_viterbi_traceback_cost(self, a, site);
        if (cost == target && cost + weight != target) {
            candidates[count++] = *stay;
        }
    }
    assert(count > 0);
    /* Use the predecessor tree before stepping forward again. */
    if (work != NULL && count > 1) {
        medoid = tsls_viterbi_medoid(self, candidates, count, work);
    }
    while (steps-- > 0) {
        tsls_state_traceback_step(&self->state, tp, TSK_DIR_FORWARD, children, NULL, 0);
    }
    if (count == 1) {
        return candidates[0];
    }
    if (medoid != NULL_NODE) {
        return medoid;
    }
    return candidates[tsls_random_below(rng, count)];
}

/* Returns the last site that the path's breakpoint at site can move to
 * without changing the path's cost (see tsls_viterbi_run_traceback), given that
 * moving it to site + 1 leaves the costs of the emissions and switches the
 * same, and that v, the node that the path copies to the left of the
 * breakpoint, is in the tree at site. The path copies its node to the right
 * of the breakpoint up to segment_end, and match holds that node's alleles.
 *
 * Moving the breakpoint from t to t + 1 has v copied at t instead, which
 * needs v to be in every tree from site t - 1 to site t, and the node to
 * the right to keep a site. The traceback's tree is moved to the right
 * through the sites tested and back again. */
static tsk_id_t
tsls_viterbi_traceback_right_bound(tsls_viterbi_t *self, tsk_tree_position_t *tp,
    const tsls_allele_t *restrict haplotype, const tsls_allele_t *restrict match,
    tsk_id_t v, tsk_id_t site, tsk_id_t segment_end)
{
    tsls_node_t *restrict tree = self->state.tree;
    const double *restrict sites_position = self->state.index->sites_position;
    const double *restrict switch_cost = self->switch_cost;
    const bool conserving = tsls_model_is_conserving(self->state.model);
    const tsk_id_t virtual_root = (tsk_id_t) self->state.num_nodes;
    tsls_children_t *children = tsls_viterbi_traceback_children(self);
    tsk_id_t bound = site;
    tsk_id_t t;
    tsls_allele_t allele;
    double cost;
    int num_steps = 0;
    bool in_tree = true;

    while (sites_position[site - 1] < tp->interval.left) {
        tsls_state_traceback_step(&self->state, tp, TSK_DIR_REVERSE, children, NULL, 0);
        num_steps--;
        in_tree = in_tree && tsls_state_traceback_in_tree(&self->state, v);
    }
    while (num_steps < 0) {
        tsls_state_traceback_step(&self->state, tp, TSK_DIR_FORWARD, children, NULL, 0);
        num_steps++;
    }
    if (in_tree) {
        /* v is in every tree from site t - 1 to site t, where the
         * breakpoint is, and so takes site t if the breakpoint moves */
        for (t = site; t + 1 < segment_end; t++) {
            tree[virtual_root].allelic_state = self->state.index->ancestral_state[t];
            tsls_state_set_allelic_state(&self->state, t);
            allele = tsls_state_traceback_allele(tree, v);
            tsls_state_clear_allelic_state(&self->state, t);
            while (sites_position[t + 1] >= tp->interval.right) {
                tsls_state_traceback_step(
                    &self->state, tp, TSK_DIR_FORWARD, children, NULL, 0);
                num_steps++;
                in_tree = in_tree && tsls_state_traceback_in_tree(&self->state, v);
            }
            /* The switch out of v into site t + 1 is forced in the
             * conserving model if v leaves the tree before it */
            cost
                = conserving && !in_tree ? self->forced_cost[t + 1] : switch_cost[t + 1];
            if (!tsls_viterbi_same_cost(
                    tsls_viterbi_emission_cost(self, t, haplotype[t], match[t])
                        + switch_cost[t],
                    tsls_viterbi_emission_cost(self, t, haplotype[t], allele) + cost)) {
                break;
            }
            bound = t + 1;
            if (!in_tree) {
                break;
            }
        }
        while (num_steps > 0) {
            tsls_state_traceback_step(
                &self->state, tp, TSK_DIR_REVERSE, children, NULL, 0);
            num_steps--;
        }
    }
    return bound;
}

/* Run the traceback over sites [start, end), moving right-to-left through
 * the trees. The state starts as the forward pass left it, after the last
 * site, and each site's delta is undone after it is processed, so that the
 * state ends as it was before the first site.
 *
 * Resolving ties reuses forward workspace: subtree_end and preorder_node
 * hold the next and previous siblings, prev_touched records gap sites,
 * touched is the traversal stack, and likelihood_nodes_tmp holds candidates.
 *
 * The flag at site j of the path's node u permits a switch into u at j.
 * It is C >= ceiling[j] where C is u's cost after site j - 1 (and the
 * tree transitions before j), as tsls_viterbi_process_site_dense
 * computes it. u inherits the state of its nearest listed ancestor r after
 * site j: any node merged into r at j had the same flag. r's state before j
 * is restored by undoing the site's own changes, and gives C as the cost it
 * last changed to, at a site s, lowered by any smaller ceiling since: so
 * the flag is C >= ceiling[j] and no ceiling after s and before j is
 * smaller than ceiling[j] (ceiling_pse[j] <= s). Explicit tie resolution also
 * considers staying at equality.
 *
 * A breakpoint of the path, where it switches from a node v to a node u,
 * can often move without changing the path's cost. path_left_min and
 * path_left_max give the first and last positions that it can move to
 * through positions that all cost the same, with the rest of the path as it
 * is. Moving the breakpoint from site t + 1 to site t has u copied at t
 * instead of v, and the switch made at t instead of t + 1, so the cost is
 * the same if
 *
 *     emission cost of v at t + switch_cost[t + 1]
 *         == emission cost of u at t + switch_cost[t],
 *
 * u is in every tree from site t to site t + 1, and v keeps a site. The
 * two sides are equal up to rounding (see tsls_viterbi_same_cost): with rates
 * that differ between the sites they are sums of different terms. This
 * doesn't use the costs of the forward pass, which are not exact for every
 * node (see tsls_viterbi_process_site_dense). The first position is
 * found by following u to the left of the breakpoint, as well as the path,
 * until the test fails. A seeded draw can place a breakpoint before the
 * last such position, as can rounding in a deterministic run. Test to the
 * right as well (see tsls_viterbi_traceback_right_bound). */
static int WARN_UNUSED
tsls_viterbi_run_traceback(tsls_viterbi_t *self, tsk_id_t start, tsk_id_t end,
    const tsls_allele_t *restrict haplotype, tsls_allele_t *restrict match,
    size_t *path_length_out, double *restrict path_left, double *restrict path_right,
    tsk_id_t *restrict path_parent, double *restrict path_left_min,
    double *restrict path_left_max)
{
    int ret = 0;
    tsk_tree_position_t tp;
    tsk_id_t site, j, u, v, max_likelihood_node, bound;
    bool recombine, tie;
    tsk_id_t stay = NULL_NODE;
    uint64_t rng = self->options.seed;
    int64_t *work = NULL;
    tsls_node_t *restrict tree = self->state.tree;
    const tsls_likelihood_t *restrict L = self->state.likelihood;
    const tsls_traceback_delta_t *delta;
    const double *restrict sites_position = self->state.index->sites_position;
    const double *restrict switch_cost = self->switch_cost;
    const double *restrict forced_cost = self->forced_cost;
    const bool conserving = tsls_model_is_conserving(self->state.model);
    tsls_children_t *children = tsls_viterbi_traceback_children(self);
    /* Every root of the traceback tree has the virtual root as its parent,
     * whose allelic state is the site's ancestral state, so the walk to find
     * a node's allele doesn't need to check for the root. */
    const tsk_id_t virtual_root = (tsk_id_t) self->state.num_nodes;
    const double start_pos = start == 0 ? 0 : sites_position[start];
    const double end_pos = end == (tsk_id_t) self->state.index->num_sites
                               ? self->state.index->sequence_length
                               : sites_position[end];
    size_t path_length = 0;
    /* The node to the right of the last breakpoint and its segment, while
     * the first position of the breakpoint is being found */
    tsk_id_t right_node = NULL_NODE;
    size_t right_segment = 0;
    /* The cost of the switch at that breakpoint, where it is now */
    double right_cost = 0;
    double left_emission, right_emission;
    bool forced;
    tsls_allele_t right_allele = TSK_NULL;
    tsls_allele_t left_allele = TSK_NULL;
    /* The site after the last of the path's current segment */
    tsk_id_t segment_end = end;

    tsk_tree_position_init(&tp, self->state.index->tree_sequence, 0);

    if (self->options.use_medoid) {
        work = calloc(self->state.num_nodes + 1, sizeof(*work));
        if (work == NULL) {
            ret = TSLS_ERR_NO_MEMORY;
            goto out;
        }
    }
    /* Prepare for the traceback and get the memory ready for recording
     * the output edges. */
    path_right[path_length] = end_pos;
    max_likelihood_node = self->max_likelihood_node[end - 1];
    assert(max_likelihood_node != NULL_NODE);
    path_parent[path_length] = max_likelihood_node;

    if (tsls_viterbi_resolve_ties(self) && conserving) {
        /* No site has a gap recorded (see tsls_viterbi_traceback_choose_node) */
        memset(
            self->prev_touched, 0, self->state.num_nodes * sizeof(*self->prev_touched));
    }
    ret = tsls_state_init_traceback_tree(
        &self->state, &tp, sites_position[end - 1], children);
    if (ret != 0) {
        goto out;
    }
    if (tsls_viterbi_resolve_ties(self)) {
        for (j = 0; j < self->state.num_likelihood_nodes; j++) {
            self->list_position[self->state.likelihood_nodes[j]] = j;
        }
        path_parent[0]
            = tsls_viterbi_traceback_choose_node(self, &tp, end - 1, &stay, &rng, work);
    }
    for (site = end - 1; site >= start; site--) {
        while (sites_position[site] < tp.interval.left) {
            tsls_state_traceback_step(
                &self->state, &tp, TSK_DIR_REVERSE, children, NULL, 0);
            if (right_node != NULL_NODE
                && !tsls_state_traceback_in_tree(&self->state, right_node)) {
                right_node = NULL_NODE;
            }
        }
        tree[virtual_root].allelic_state = self->state.index->ancestral_state[site];
        tsls_state_set_allelic_state(&self->state, site);
        match[site] = tsls_state_traceback_allele(tree, path_parent[path_length]);
        if (right_node != NULL_NODE) {
            right_allele = tsls_state_traceback_allele(tree, right_node);
        }

        /* Traverse up the tree from the current node. The first node in the
         * list after this site that we meet tells us whether we need to
         * recombine. Every root is listed. */
        u = path_parent[path_length];
        while (tree[u].traceback_flag != 1) {
            u = tree[u].parent;
            assert(u != virtual_root);
        }
        delta = &self->traceback[site];
        tsls_viterbi_restore_entries(
            self, delta, delta->num_transition, delta->size, tree);
        assert(L[u].value >= 0);
        recombine = site > start && L[u].value >= self->ceiling[site]
                    && self->ceiling_pse[site] <= L[u].site;
        tsls_viterbi_restore_entries(self, delta, 0, delta->num_transition, tree);
        v = NULL_NODE;
        forced = false;
        if (recombine) {
            if (tsls_viterbi_resolve_ties(self)) {
                stay = path_parent[path_length];
                v = tsls_viterbi_traceback_choose_node(
                    self, &tp, site - 1, &stay, &rng, work);
                recombine = v != stay;
                forced = conserving && self->prev_touched[v] == site;
            } else {
                v = self->forced_source[site];
                forced = v != NULL_NODE;
                if (!forced) {
                    v = self->max_likelihood_node[site - 1];
                }
            }
            assert(v != NULL_NODE);
            left_allele = tsls_state_traceback_allele(tree, v);
        }
        tsls_state_clear_allelic_state(&self->state, site);

        if (right_node != NULL_NODE) {
            /* Whether the breakpoint to the right can move to this site,
             * which the path's node here must not lose as its last */
            tie = tsls_viterbi_same_cost(
                tsls_viterbi_emission_cost(self, site, haplotype[site], match[site])
                    + right_cost,
                tsls_viterbi_emission_cost(self, site, haplotype[site], right_allele)
                    + switch_cost[site]);
            if (tie && !recombine && site > start) {
                path_left_min[right_segment] = sites_position[site];
                /* The path's node is in every tree from the site before */
                right_cost = switch_cost[site];
            } else {
                right_node = NULL_NODE;
            }
        }
        if (recombine) {
            /* Whether the breakpoint can move to the next site, which the
             * path's node there must not lose as its last */
            bound = site;
            if (site + 1 < segment_end && !forced
                && tsls_state_traceback_in_tree(&self->state, v)) {
                /* The cost of the switch at the next site is known only
                 * once the trees up to it have been looked at, so this is
                 * for any that it can have */
                right_emission = tsls_viterbi_emission_cost(
                                     self, site, haplotype[site], match[site])
                                 + switch_cost[site];
                left_emission = tsls_viterbi_emission_cost(
                    self, site, haplotype[site], left_allele);
                if (tsls_viterbi_same_cost(
                        right_emission, left_emission + switch_cost[site + 1])
                    || (conserving
                        && tsls_viterbi_same_cost(
                            right_emission, left_emission + forced_cost[site + 1]))) {
                    bound = tsls_viterbi_traceback_right_bound(
                        self, &tp, haplotype, match, v, site, segment_end);
                }
            }
            path_left[path_length] = sites_position[site];
            path_left_min[path_length] = sites_position[site];
            path_left_max[path_length] = sites_position[bound];
            right_node = path_parent[path_length];
            right_segment = path_length;
            right_cost = forced ? forced_cost[site] : switch_cost[site];
            segment_end = site;
            path_length++;
            /* Start the next output edge */
            path_right[path_length] = sites_position[site];
            path_parent[path_length] = v;
        }
    }
    if (self->state.flags & TSLS_EXTENDED_CHECKS) {
        /* Undoing every site leaves the state before the first: only the
         * roots of the first tree listed, at cost 0 */
        for (u = 0; u < virtual_root; u++) {
            assert(tree[u].traceback_flag == -1
                   || (L[u].value == 0 && L[u].site == start - 1));
        }
    }
    path_left[path_length] = start_pos;
    path_left_min[path_length] = start_pos;
    path_left_max[path_length] = start_pos;
    path_length++;
    *path_length_out = path_length;
out:
    free(work);
    tsk_tree_position_free(&tp);
    return ret;
}

/* Free the memory of the traceback, which grows to what the largest run
 * needed, and go back to one block. The traceback of the last run is lost;
 * its statistics are kept. This must not be called during a run. */
int
tsls_viterbi_release_memory(tsls_viterbi_t *self)
{
    int ret = 0;

    memset(self->traceback, 0, self->state.index->num_sites * sizeof(*self->traceback));
    tsls_blockalloc_free(&self->traceback_allocator);
    if (tsls_blockalloc_init(&self->traceback_allocator, self->traceback_block_size)
        != 0) {
        ret = TSLS_ERR_NO_MEMORY;
    }
    return ret;
}

static int
tsls_viterbi_reset_traceback(tsls_viterbi_t *self)
{
    int ret = 0;

    if (self->traceback_allocator.total_size > self->traceback_realloc_size) {
        ret = tsls_viterbi_release_memory(self);
        if (ret != 0) {
            goto out;
        }
    } else {
        tsls_blockalloc_reset(&self->traceback_allocator);
    }
    self->total_traceback_size = 0;
    self->total_delta_size = 0;
    self->num_sparse_sites = 0;
out:
    return ret;
}

/* Run the Viterbi algorithm and traceback. The path's segments are listed
 * from right to left. path_left_min and path_left_max give, for each
 * segment, the first and last positions that its left end can move to
 * without changing the likelihood of the path (see tsls_viterbi_run_traceback).
 * If output is not NULL, the normalised values and recombination_required
 * flags stored in the traceback at each site are also stored in output,
 * with the maximum likelihood (before normalisation) as the normalisation
 * factor. */
int
tsls_viterbi_run(tsls_viterbi_t *self, const tsls_allele_t *haplotype,
    const double *recombination_probability, const double *mismatch_probability,
    const tsls_viterbi_options_t *options, tsk_id_t start, tsk_id_t end,
    tsls_allele_t *matched_haplotype, size_t *path_length, double *path_left,
    double *path_right, tsk_id_t *path_parent, double *path_left_min,
    double *path_left_max, tsls_compressed_matrix_t *output)
{
    int ret = 0;
    bool valid_window = false;

    if (options != NULL) {
        if (options->sample_ties && options->use_medoid) {
            ret = TSLS_ERR_BAD_PARAM_VALUE;
            goto out;
        }
        if (!(options->prune_threshold >= 0 && options->prune_threshold <= 1)) {
            ret = TSLS_ERR_BAD_PRUNING;
            goto out;
        }
        self->options = *options;
    }
    tsls_state_set_probabilities(
        &self->state, recombination_probability, mismatch_probability);
    if (start < 0 || end > (tsk_id_t) self->state.index->num_sites || start >= end) {
        ret = TSLS_ERR_BAD_SITE_RANGE;
        goto out;
    }
    if (output != NULL && output->num_sites != self->state.index->num_sites) {
        ret = TSLS_ERR_BAD_SITE_RANGE;
        goto out;
    }
    valid_window = true;
    ret = tsls_viterbi_reset_traceback(self);
    if (ret != 0) {
        goto out;
    }
    ret = tsls_viterbi_run_sites(self, start, end, haplotype, output);
    if (ret != 0) {
        goto out;
    }
    ret = tsls_viterbi_run_traceback(self, start, end, haplotype, matched_haplotype,
        path_length, path_left, path_right, path_parent, path_left_min, path_left_max);
out:
    /* Reset the per-site state for the next call. Only the sites in the
     * window can have been set, and resetting just these matters for short
     * windows (tsinfer's early ancestors) on long sequences. */
    if (valid_window) {
        memset(self->traceback + start, 0,
            (size_t) (end - start) * sizeof(*self->traceback));
        memset(self->max_likelihood_node + start, 0xff,
            (size_t) (end - start) * sizeof(*self->max_likelihood_node));
    }
    tsls_state_clear_probabilities(&self->state);
    memset(&self->options, 0, sizeof(self->options));
    return ret;
}

double
tsls_viterbi_get_mean_traceback_size(tsls_viterbi_t *self)
{
    if (self->state.index->num_sites == 0) {
        return 0;
    }
    return (double) self->total_traceback_size / ((double) self->state.index->num_sites);
}

double
tsls_viterbi_get_mean_delta_size(const tsls_viterbi_t *self)
{
    if (self->stats_num_sites == 0) {
        return 0;
    }
    return (double) self->total_delta_size / (double) self->stats_num_sites;
}

double
tsls_viterbi_get_mean_num_values(const tsls_viterbi_t *self)
{
    if (self->stats_num_sites == 0) {
        return 0;
    }
    return (double) self->stats_total_values / (double) self->stats_num_sites;
}

double
tsls_viterbi_get_mean_num_updated(const tsls_viterbi_t *self)
{
    if (self->stats_num_sites == 0) {
        return 0;
    }
    return (double) self->stats_total_updated / (double) self->stats_num_sites;
}

size_t
tsls_viterbi_get_total_memory(tsls_viterbi_t *self)
{
    return self->traceback_allocator.total_size;
}

/*===================================================================
 * Allele probabilities
 *===================================================================
 */

/* A tsls_allele_probabilities_t gives the probability that each site of a
 * haplotype was copied from a node with each allele, which is the sum over
 * those nodes of the product of the forward and backward values, without
 * storing either matrix. It has its own state, which is as large as a
 * tree, and shares nothing with the algorithms above but the index.
 *
 * At a site where the haplotype is missing, every node has the same
 * emission, so the forward recursion applies one affine map to the value
 * of every node that stays in the tree, and so does the backward
 * recursion. Until the values of the nodes are next computed one by one
 * (a break), the value of a node at a site is P * (y + S), where P and S
 * are two numbers for the site (the frame) and y is the node's and does
 * not change. A node that enters the tree has the value 0, which is
 * y = -S. A missing site therefore costs the changes to the tree, and not
 * a pass over the nodes.
 *
 * With f and g the y of the forward and backward values, the probability
 * of copying a node below w is
 *
 *   PF * PB * (FG(w) + SB * F(w) + SF * G(w) + SF * SB * N(w))
 *
 * where FG, F, G and N are the sums of f * g, f, g and 1 over the nodes
 * below w. They are kept for every node in the backward pass, by walking
 * to the root as edges are removed and inserted, so a missing site is a
 * lookup at the nodes of its mutations.
 *
 * A site with an allele is a break, and so is a site where P would leave
 * [TSLS_SMALL_FRAME, TSLS_LARGE_FRAME]: the sums lose precision in
 * proportion to the square of how far P has moved, because the y of a
 * node that enters the tree is as large as S. The forward pass stores the
 * y before each break as a snapshot (for a root, and for a node whose y
 * differs from its parent's), the frame of each site, and the y of each
 * node as it leaves the tree. The backward pass stores nothing.
 *
 * The sums are kept by adding and taking away, and a sum that has held a
 * large value keeps the rounding error of it after the value has gone: when
 * nodes with nearly all of the probability leave the tree, what the sums
 * hold for the rest can be all error. The terms of the expression above
 * also cancel for a node that entered the tree since the last break, whose
 * f is negative. So each pass keeps the sum of the sizes of what has been
 * in its sums, from which it estimates the rounding error of a site (see
 * tsls_allele_probabilities_sum_error). A site whose error may be more than
 * TSLS_ALLELE_PROBABILITIES_TOLERANCE is computed from the values of the
 * nodes one by one, in which nothing cancels: in the forward pass as a
 * break, and in the backward pass by a pass over the nodes, after which
 * the sums are set from the values of the nodes again.
 *
 * A node has a slot while it is in the tree, and the state of the nodes
 * is by slot, so that it is as large as the tree and not as the tree
 * sequence. The slot of a node that leaves goes to the next that enters.
 */

#define TSLS_SMALL_FRAME 1e-2
#define TSLS_LARGE_FRAME 1e2
/* The most that rounding in the sums may change the sum of the forward or
 * backward values at a site, as a part of it, or the probability of an
 * allele */
#define TSLS_ALLELE_PROBABILITIES_TOLERANCE 1e-9

/* The sums over the nodes below a node, including itself */
#define SUM_N  0
#define SUM_F  1
#define SUM_G  2
#define SUM_FG 3

int
tsls_allele_probabilities_free(tsls_allele_probabilities_t *self)
{
    tsls_safe_free(self->slot);
    tsls_safe_free(self->returning);
    tsls_safe_free(self->tree);
    tsls_safe_free(self->value);
    tsls_safe_free(self->free_slots);
    tsls_safe_free(self->isolated);
    tsls_safe_free(self->stack);
    tsls_safe_free(self->frame_P);
    tsls_safe_free(self->frame_S);
    tsls_safe_free(self->is_break);
    tsls_safe_free(self->pre_P);
    tsls_safe_free(self->pre_S);
    tsls_safe_free(self->pre_b);
    tsls_safe_free(self->snap_start);
    tsls_safe_free(self->snap_end);
    tsls_safe_free(self->snap_nodes);
    tsls_safe_free(self->snap_values);
    tsls_safe_free(self->leave_position);
    tsls_safe_free(self->leave_node);
    tsls_safe_free(self->leave_value);
    return 0;
}

/* The index is borrowed, and must not be changed or freed while this is in
 * use. An index can be shared between objects (including in different
 * threads). */
int
tsls_allele_probabilities_alloc(
    tsls_allele_probabilities_t *self, const tsls_index_t *index, int model)
{
    int ret = 0;
    const size_t N = TSK_MAX(index->num_nodes, 1);
    const size_t num_sites = index->num_sites;

    memset(self, 0, sizeof(*self));
    if (!tsls_model_is_valid(model)) {
        ret = TSLS_ERR_BAD_PARAM_VALUE;
        goto out;
    }
    self->index = index;
    self->model = model;
    /* The arrays by slot are as long as the number of nodes, but only the
     * slots that are used are written to */
    self->slot = malloc(N * sizeof(*self->slot));
    self->returning = calloc(N, sizeof(*self->returning));
    self->tree = malloc(N * sizeof(*self->tree));
    self->value = malloc(N * sizeof(*self->value));
    self->free_slots = malloc(N * sizeof(*self->free_slots));
    self->isolated = malloc(N * sizeof(*self->isolated));
    self->stack = malloc(N * sizeof(*self->stack));
    self->frame_P = malloc((num_sites + 1) * sizeof(*self->frame_P));
    self->frame_S = malloc((num_sites + 1) * sizeof(*self->frame_S));
    self->is_break = malloc((num_sites + 1) * sizeof(*self->is_break));
    self->pre_P = malloc((num_sites + 1) * sizeof(*self->pre_P));
    self->pre_S = malloc((num_sites + 1) * sizeof(*self->pre_S));
    self->pre_b = malloc((num_sites + 1) * sizeof(*self->pre_b));
    self->snap_start = calloc(num_sites + 1, sizeof(*self->snap_start));
    self->snap_end = calloc(num_sites + 1, sizeof(*self->snap_end));
    if (self->slot == NULL || self->returning == NULL || self->tree == NULL
        || self->value == NULL || self->free_slots == NULL || self->isolated == NULL
        || self->stack == NULL || self->frame_P == NULL || self->frame_S == NULL
        || self->is_break == NULL || self->pre_P == NULL || self->pre_S == NULL
        || self->pre_b == NULL || self->snap_start == NULL || self->snap_end == NULL) {
        ret = TSLS_ERR_NO_MEMORY;
    }
out:
    return ret;
}

/* Empty the tree, at the start of a pass. */
static void
tsls_allele_probabilities_clear_tree(tsls_allele_probabilities_t *self)
{
    memset(self->slot, 0xff, TSK_MAX(self->index->num_nodes, 1) * sizeof(*self->slot));
    self->num_slots = 0;
    self->num_free = 0;
    self->num_isolated = 0;
    self->tree_change = 0;
    self->num_tree = 0;
    self->total_f = 0;
    self->total_g = 0;
    self->total_fg = 0;
    self->size_f = 0;
    self->size_g = 0;
    self->size_fg = 0;
    self->num_updates = 0;
    self->min_entered = INFINITY;
    self->P = 1;
    self->S = 0;
    self->left_total = 0;
    self->entering_value = 0;
}

/* Returns an estimate of the rounding error of a sum that is kept by adding
 * terms and taking them away, as a multiple of the sum of the sizes of the
 * terms that have been in it (size_f etc.): each change rounds the sum,
 * which is never larger than that. */
static inline double
tsls_allele_probabilities_sum_error(const tsls_allele_probabilities_t *self)
{
    return (double) (self->num_updates + 2) * DBL_EPSILON;
}

/* Returns whether the values of the nodes are still known well enough when
 * the specified increment is added to the S of the frame. A value is
 * P * (y + S), and y + S is known to within the rounding of S. That is
 * nothing beside the value of a node that has been in the tree since the
 * frame began, whose y is not negative, but a node that entered the tree
 * since has a y near -S, and its value is only what S has gained since: if
 * that is much smaller than S, as when a rate is much smaller than those
 * of the sites before it, the value is lost. */
static inline bool
tsls_allele_probabilities_frame_is_exact(
    const tsls_allele_probabilities_t *self, double increment)
{
    const double S = self->S + increment;

    return increment == 0
           || (self->min_entered + S) * TSLS_ALLELE_PROBABILITIES_TOLERANCE
                  >= S * DBL_EPSILON;
}

/* Returns the slot given to node u, which is entering the tree. */
static inline int32_t
tsls_allele_probabilities_enter(tsls_allele_probabilities_t *self, tsk_id_t u)
{
    int32_t s;
    tsls_slot_value_t *value;

    if (self->num_free > 0) {
        self->num_free--;
        s = self->free_slots[self->num_free];
    } else {
        s = self->num_slots;
        self->num_slots++;
    }
    self->slot[u] = s;
    self->tree[s].parent = -1;
    self->tree[s].num_children = 0;
    value = &self->value[s];
    value->node = u;
    value->snap_key = TSK_NULL;
    value->allele_site = TSK_NULL;
    value->isolated_at = 0;
    self->num_tree++;
    return s;
}

/* Free the slot of a node that has left the tree. */
static inline void
tsls_allele_probabilities_leave(tsls_allele_probabilities_t *self, int32_t s)
{
    self->slot[self->value[s].node] = -1;
    self->value[s].node = TSK_NULL;
    self->free_slots[self->num_free] = s;
    self->num_free++;
    self->num_tree--;
}

/* Note that the node in slot s may have left the tree, if it has no edges. */
static inline void
tsls_allele_probabilities_check_isolated(tsls_allele_probabilities_t *self, int32_t s)
{
    if (self->tree[s].parent == -1 && self->tree[s].num_children == 0
        && self->value[s].isolated_at != self->tree_change) {
        self->value[s].isolated_at = self->tree_change;
        self->isolated[self->num_isolated] = s;
        self->num_isolated++;
    }
}

static inline bool
tsls_allele_probabilities_has_left(const tsls_allele_probabilities_t *self, int32_t s)
{
    return self->tree[s].parent == -1 && self->tree[s].num_children == 0;
}

static int WARN_UNUSED
tsls_allele_probabilities_expand_snapshots(
    tsls_allele_probabilities_t *self, size_t num_values)
{
    int ret = 0;
    const size_t size = self->snap_size + num_values;
    size_t capacity;
    void *p;

    if (size > self->snap_capacity) {
        capacity = TSK_MAX(TSK_MAX(size, 2 * self->snap_capacity), 64);
        p = realloc(self->snap_nodes, capacity * sizeof(*self->snap_nodes));
        if (p == NULL) {
            ret = TSLS_ERR_NO_MEMORY;
            goto out;
        }
        self->snap_nodes = p;
        p = realloc(self->snap_values, capacity * sizeof(*self->snap_values));
        if (p == NULL) {
            ret = TSLS_ERR_NO_MEMORY;
            goto out;
        }
        self->snap_values = p;
        self->snap_capacity = capacity;
    }
out:
    return ret;
}

/* Store the f of the nodes in the tree as snapshot key: of the roots, and
 * of the nodes whose f differs from their parent's. */
static int WARN_UNUSED
tsls_allele_probabilities_store_snapshot(tsls_allele_probabilities_t *self, tsk_id_t key)
{
    int ret = 0;
    const tsls_slot_tree_t *restrict tree = self->tree;
    const tsls_slot_value_t *restrict value = self->value;
    size_t size;
    int32_t s, p;

    ret = tsls_allele_probabilities_expand_snapshots(self, (size_t) self->num_slots);
    if (ret != 0) {
        goto out;
    }
    size = self->snap_size;
    self->snap_start[key] = size;
    for (s = 0; s < self->num_slots; s++) {
        if (value[s].node != TSK_NULL) {
            p = tree[s].parent;
            if (p == -1 || value[s].f != value[p].f) {
                self->snap_nodes[size] = value[s].node;
                self->snap_values[size] = value[s].f;
                size++;
            }
        }
    }
    self->snap_end[key] = size;
    self->snap_size = size;
out:
    return ret;
}

/* Set the snap_value of every node in the tree from snapshot key: a node
 * that was not stored has the value of its nearest ancestor that was. */
static void
tsls_allele_probabilities_load_snapshot(tsls_allele_probabilities_t *self, tsk_id_t key)
{
    const tsls_slot_tree_t *restrict tree = self->tree;
    tsls_slot_value_t *restrict value = self->value;
    double x;
    size_t j;
    int32_t s, u, v;

    for (j = self->snap_start[key]; j < self->snap_end[key]; j++) {
        s = self->slot[self->snap_nodes[j]];
        value[s].snap_key = key;
        value[s].snap_value = self->snap_values[j];
    }
    for (s = 0; s < self->num_slots; s++) {
        if (value[s].node != TSK_NULL) {
            v = s;
            while (value[v].snap_key != key) {
                v = tree[v].parent;
            }
            x = value[v].snap_value;
            for (u = s; u != v; u = tree[u].parent) {
                value[u].snap_key = key;
                value[u].snap_value = x;
            }
        }
    }
}

/* Give the nodes of the site's mutations that are in the tree their
 * alleles. A later mutation on a node replaces an earlier one. */
static void
tsls_allele_probabilities_mark_mutations(
    tsls_allele_probabilities_t *self, tsk_id_t site)
{
    const tsls_index_t *index = self->index;
    const tsk_size_t stop = index->site_mutations_offset[site + 1];
    tsk_size_t j;
    int32_t s;

    for (j = index->site_mutations_offset[site]; j < stop; j++) {
        s = self->slot[index->mutation_node[j]];
        if (s != -1) {
            self->value[s].allele_site = site;
            self->value[s].allele = index->mutation_derived_state[j];
        }
    }
}

/* Returns the allele at the site of the node in slot s, after
 * tsls_allele_probabilities_mark_mutations: that of its nearest ancestor
 * with a mutation, or the ancestral state. The nodes passed on the way are
 * given it too. */
static inline tsls_allele_t
tsls_allele_probabilities_node_allele(
    tsls_allele_probabilities_t *self, int32_t s, tsk_id_t site)
{
    const tsls_slot_tree_t *restrict tree = self->tree;
    tsls_slot_value_t *restrict value = self->value;
    tsls_allele_t allele;
    int32_t v = s;

    while (value[v].allele_site != site && tree[v].parent != -1) {
        v = tree[v].parent;
    }
    if (value[v].allele_site != site) {
        value[v].allele_site = site;
        value[v].allele = self->index->ancestral_state[site];
    }
    allele = value[v].allele;
    for (; s != v; s = tree[s].parent) {
        value[s].allele_site = site;
        value[s].allele = allele;
    }
    return allele;
}

/* Insert the edge from p to c in the forward pass. A node that enters the
 * tree has the value 0. */
static inline void
tsls_allele_probabilities_insert_edge_forward(
    tsls_allele_probabilities_t *self, tsk_id_t p, tsk_id_t c)
{
    const tsk_id_t nodes[2] = { p, c };
    int32_t s;
    int j;

    for (j = 0; j < 2; j++) {
        if (self->slot[nodes[j]] == -1) {
            s = tsls_allele_probabilities_enter(self, nodes[j]);
            self->value[s].f = -self->S;
            self->total_f -= self->S;
            self->size_f += self->S;
            self->num_updates++;
            self->min_entered = TSK_MIN(self->min_entered, -self->S);
        }
    }
    self->tree[self->slot[c]].parent = self->slot[p];
    self->tree[self->slot[p]].num_children++;
}

/* Apply the edge removals and insertions of the tree position, which has
 * just moved to the next tree, in the forward pass. */
static int WARN_UNUSED
tsls_allele_probabilities_update_tree_forward(
    tsls_allele_probabilities_t *self, const tsk_tree_position_t *tp)
{
    int ret = 0;
    const tsls_index_t *index = self->index;
    const tsls_edge_t *restrict out = tsls_index_get_edges(index, tp->out.order);
    const tsls_edge_t *restrict in = tsls_index_get_edges(index, tp->in.order);
    tsls_slot_tree_t *restrict tree = self->tree;
    size_t capacity;
    void *p;
    tsk_id_t j;
    int32_t s, c, k;

    self->tree_change++;
    self->num_isolated = 0;
    for (j = tp->out.start; j != tp->out.stop; j += tp->direction) {
        c = self->slot[out[j].child];
        s = self->slot[out[j].parent];
        tree[c].parent = -1;
        tree[s].num_children--;
        tsls_allele_probabilities_check_isolated(self, c);
        tsls_allele_probabilities_check_isolated(self, s);
    }
    for (j = tp->in.start; j != tp->in.stop; j += tp->direction) {
        tsls_allele_probabilities_insert_edge_forward(self, in[j].parent, in[j].child);
    }
    if (self->num_left + (size_t) self->num_isolated > self->leave_capacity) {
        capacity = TSK_MAX(TSK_MAX(self->num_left + (size_t) self->num_isolated,
                               2 * self->leave_capacity),
            16);
        p = realloc(self->leave_position, capacity * sizeof(*self->leave_position));
        if (p == NULL) {
            ret = TSLS_ERR_NO_MEMORY;
            goto out;
        }
        self->leave_position = p;
        p = realloc(self->leave_node, capacity * sizeof(*self->leave_node));
        if (p == NULL) {
            ret = TSLS_ERR_NO_MEMORY;
            goto out;
        }
        self->leave_node = p;
        p = realloc(self->leave_value, capacity * sizeof(*self->leave_value));
        if (p == NULL) {
            ret = TSLS_ERR_NO_MEMORY;
            goto out;
        }
        self->leave_value = p;
        self->leave_capacity = capacity;
    }
    for (k = 0; k < self->num_isolated; k++) {
        s = self->isolated[k];
        if (tsls_allele_probabilities_has_left(self, s)) {
            self->leave_position[self->num_left] = tp->interval.left;
            self->leave_node[self->num_left] = self->value[s].node;
            self->leave_value[self->num_left] = self->value[s].f;
            self->num_left++;
            self->left_total += self->P * (self->value[s].f + self->S);
            self->total_f -= self->value[s].f;
            self->num_updates++;
            tsls_allele_probabilities_leave(self, s);
        }
    }
    if (self->num_tree == 0) {
        /* Not what is left of the values by rounding */
        self->total_f = 0;
        self->size_f = 0;
        self->num_updates = 0;
    }
out:
    return ret;
}

/* The forward pass, which sets the normalisation factor of each site. */
static int WARN_UNUSED
tsls_allele_probabilities_forward(tsls_allele_probabilities_t *self, double *nf)
{
    int ret = 0;
    const tsls_index_t *index = self->index;
    const double *restrict position = index->sites_position;
    const double *restrict rho = self->recombination_probability;
    const double *restrict mu = self->mismatch_probability;
    const tsls_allele_t *restrict h = self->haplotype;
    const tsk_id_t num_sites = (tsk_id_t) index->num_sites;
    tsls_slot_value_t *restrict value = self->value;
    const tsls_edge_t *restrict in;
    tsk_tree_position_t tp;
    double n, T, num_alleles, match, a, b, scale, total, x, P, S;
    tsk_id_t site, j;
    int32_t s;
    bool valid, framed;

    tsk_tree_position_init(&tp, index->tree_sequence, 0);
    tsls_allele_probabilities_clear_tree(self);
    ret = seek_tree_position(&tp, position[0]);
    if (ret != 0) {
        goto out;
    }
    in = tsls_index_get_edges(index, tp.in.order);
    for (j = tp.in.start; j != tp.in.stop; j += tp.direction) {
        if (seek_edge_covers(&tp, &in[j], position[0])) {
            tsls_allele_probabilities_insert_edge_forward(
                self, in[j].parent, in[j].child);
        }
    }
    /* Every node in the tree starts with the same value. T is the sum of
     * the values at the last site. */
    n = tsls_model_num_nodes(index, self->model, 0);
    for (s = 0; s < self->num_slots; s++) {
        value[s].f = 1 / n;
    }
    self->total_f = self->num_tree / n;
    self->size_f = self->total_f;
    self->num_updates = 0;
    self->min_entered = INFINITY;
    T = self->total_f;

    for (site = 0; site < num_sites; site++) {
        while (!(
            tp.interval.left <= position[site] && position[site] < tp.interval.right)) {
            valid = tsk_tree_position_next(&tp);
            assert(valid);
            (void) valid;
            ret = tsls_allele_probabilities_update_tree_forward(self, &tp);
            if (ret != 0) {
                goto out;
            }
        }
        num_alleles = (double) index->num_alleles[site];
        match = 1 - (num_alleles - 1) * mu[site];
        a = 1 - rho[site];
        /* What each node gets by recombination: from every node of the
         * last site, and in the conserving model the rest of the nodes
         * that have left the tree since */
        n = tsls_model_num_nodes(index, self->model, site);
        b = rho[site] * T / n;
        if (tsls_model_is_conserving(self->model)) {
            b += a * self->left_total / n;
        }
        self->left_total = 0;
        scale = self->P * a * match;
        framed = false;
        total = 0;
        if (h[site] == TSLS_MISSING_DATA && TSLS_SMALL_FRAME < scale
            && scale < TSLS_LARGE_FRAME) {
            P = self->P * a;
            S = self->S + b / P;
            P *= match;
            total = P * (self->total_f + S * self->num_tree);
            /* The site is a break if the values of the nodes would not be
             * known well enough in the frame, or their sum, which is the
             * normalisation factor, from the sum that is kept */
            if (total > 0
                && tsls_allele_probabilities_frame_is_exact(self, b / (self->P * a))
                && P * (self->size_f + S * self->num_tree)
                           * tsls_allele_probabilities_sum_error(self)
                       <= TSLS_ALLELE_PROBABILITIES_TOLERANCE * total) {
                framed = true;
                self->P = P / total;
                self->S = S;
                T = 1;
                self->frame_P[site] = self->P;
                self->frame_S[site] = self->S;
            }
        }
        if (!framed) {
            self->is_break[site] = true;
            self->pre_P[site] = self->P;
            self->pre_S[site] = self->S;
            self->pre_b[site] = b;
            ret = tsls_allele_probabilities_store_snapshot(self, site);
            if (ret != 0) {
                goto out;
            }
            tsls_allele_probabilities_mark_mutations(self, site);
            total = 0;
            for (s = 0; s < self->num_slots; s++) {
                if (value[s].node != TSK_NULL) {
                    x = (a * (self->P * (value[s].f + self->S)) + b)
                        * emission_probability(
                            tsls_allele_probabilities_node_allele(self, s, site),
                            h[site], mu[site], num_alleles);
                    value[s].f = x;
                    total += x;
                }
            }
            if (!(total > 0)) {
                ret = TSLS_ERR_MATCH_IMPOSSIBLE;
                goto out;
            }
            T = 0;
            for (s = 0; s < self->num_slots; s++) {
                if (value[s].node != TSK_NULL) {
                    x = TSK_MAX(value[s].f / total, DBL_MIN);
                    value[s].f = x;
                    T += x;
                }
            }
            self->P = 1;
            self->S = 0;
            self->total_f = T;
            self->size_f = T;
            self->num_updates = 0;
            self->min_entered = INFINITY;
            self->frame_P[site] = 1;
            self->frame_S[site] = 0;
        }
        nf[site] = total;
    }
    if (!self->is_break[num_sites - 1]) {
        ret = tsls_allele_probabilities_store_snapshot(self, num_sites);
    }
out:
    tsk_tree_position_free(&tp);
    return ret;
}

/* Set the sums of f, g and f * g below every node in the tree, from the
 * leaves upwards, and their totals over the tree, with the sizes that the
 * error of the sums is estimated from. The numbers of nodes below are up
 * to date. */
static void
tsls_allele_probabilities_rebuild_sums(tsls_allele_probabilities_t *self)
{
    tsls_slot_tree_t *restrict tree = self->tree;
    tsls_slot_value_t *restrict value = self->value;
    int32_t *restrict stack = self->stack;
    double total_f = 0;
    double total_g = 0;
    double total_fg = 0;
    double size_f = 0;
    double size_g = 0;
    double size_fg = 0;
    int32_t s, p;
    int32_t top = 0;

    for (s = 0; s < self->num_slots; s++) {
        if (value[s].node != TSK_NULL) {
            tree[s].sums[SUM_F] = value[s].f;
            tree[s].sums[SUM_G] = value[s].g;
            tree[s].sums[SUM_FG] = value[s].f * value[s].g;
            total_f += tree[s].sums[SUM_F];
            total_g += tree[s].sums[SUM_G];
            total_fg += tree[s].sums[SUM_FG];
            size_f += fabs(tree[s].sums[SUM_F]);
            size_g += fabs(tree[s].sums[SUM_G]);
            size_fg += fabs(tree[s].sums[SUM_FG]);
            value[s].pending = tree[s].num_children;
            if (value[s].pending == 0) {
                stack[top] = s;
                top++;
            }
        }
    }
    while (top > 0) {
        top--;
        s = stack[top];
        p = tree[s].parent;
        if (p != -1) {
            tree[p].sums[SUM_F] += tree[s].sums[SUM_F];
            tree[p].sums[SUM_G] += tree[s].sums[SUM_G];
            tree[p].sums[SUM_FG] += tree[s].sums[SUM_FG];
            value[p].pending--;
            if (value[p].pending == 0) {
                stack[top] = p;
                top++;
            }
        }
    }
    self->total_f = total_f;
    self->total_g = total_g;
    self->total_fg = total_fg;
    self->size_f = size_f;
    self->size_g = size_g;
    self->size_fg = size_fg;
    self->num_updates = 0;
}

/* Insert the edge from p to c in the backward pass. A node that enters
 * the tree has the backward value 0, and the f that it left with in the
 * forward pass. */
static inline void
tsls_allele_probabilities_insert_edge_backward(
    tsls_allele_probabilities_t *self, tsk_id_t p, tsk_id_t c)
{
    const tsk_id_t nodes[2] = { p, c };
    tsls_slot_tree_t *restrict tree = self->tree;
    tsls_slot_value_t *value;
    int32_t s, child;
    int j;

    for (j = 0; j < 2; j++) {
        if (self->slot[nodes[j]] == -1) {
            s = tsls_allele_probabilities_enter(self, nodes[j]);
            value = &self->value[s];
            value->f = self->returning[nodes[j]];
            /* The value of the node is entering_value in the frame */
            value->g = self->entering_value / self->P - self->S;
            self->min_entered = TSK_MIN(self->min_entered, value->g);
            tree[s].sums[SUM_N] = 1;
            tree[s].sums[SUM_F] = value->f;
            tree[s].sums[SUM_G] = value->g;
            tree[s].sums[SUM_FG] = value->f * value->g;
            self->total_f += tree[s].sums[SUM_F];
            self->total_g += tree[s].sums[SUM_G];
            self->total_fg += tree[s].sums[SUM_FG];
            self->size_f += fabs(tree[s].sums[SUM_F]);
            self->size_g += fabs(tree[s].sums[SUM_G]);
            self->size_fg += fabs(tree[s].sums[SUM_FG]);
        }
    }
    self->num_updates++;
    child = self->slot[c];
    s = self->slot[p];
    tree[child].parent = s;
    tree[s].num_children++;
    for (; s != -1; s = tree[s].parent) {
        tree[s].sums[SUM_N] += tree[child].sums[SUM_N];
        tree[s].sums[SUM_F] += tree[child].sums[SUM_F];
        tree[s].sums[SUM_G] += tree[child].sums[SUM_G];
        tree[s].sums[SUM_FG] += tree[child].sums[SUM_FG];
    }
}

/* Apply the edge removals and insertions of the tree position, which has
 * just moved to the previous tree, in the backward pass. */
static void
tsls_allele_probabilities_update_tree_backward(tsls_allele_probabilities_t *self,
    const tsk_tree_position_t *tp, size_t *num_returned)
{
    const tsls_index_t *index = self->index;
    const tsls_edge_t *restrict out = tsls_index_get_edges(index, tp->out.order);
    const tsls_edge_t *restrict in = tsls_index_get_edges(index, tp->in.order);
    tsls_slot_tree_t *restrict tree = self->tree;
    const tsls_slot_value_t *value;
    size_t top = *num_returned;
    tsk_id_t j;
    int32_t s, c, k;

    /* The nodes that the forward pass saw leave the tree here come back
     * with the y that they had */
    while (top > 0 && self->leave_position[top - 1] == tp->interval.right) {
        top--;
        self->returning[self->leave_node[top]] = self->leave_value[top];
    }
    *num_returned = top;
    self->tree_change++;
    self->num_isolated = 0;
    for (j = tp->out.start; j != tp->out.stop; j += tp->direction) {
        c = self->slot[out[j].child];
        s = self->slot[out[j].parent];
        tree[c].parent = -1;
        tree[s].num_children--;
        tsls_allele_probabilities_check_isolated(self, c);
        tsls_allele_probabilities_check_isolated(self, s);
        self->num_updates++;
        for (; s != -1; s = tree[s].parent) {
            tree[s].sums[SUM_N] -= tree[c].sums[SUM_N];
            tree[s].sums[SUM_F] -= tree[c].sums[SUM_F];
            tree[s].sums[SUM_G] -= tree[c].sums[SUM_G];
            tree[s].sums[SUM_FG] -= tree[c].sums[SUM_FG];
        }
    }
    for (j = tp->in.start; j != tp->in.stop; j += tp->direction) {
        tsls_allele_probabilities_insert_edge_backward(self, in[j].parent, in[j].child);
    }
    for (k = 0; k < self->num_isolated; k++) {
        s = self->isolated[k];
        if (tsls_allele_probabilities_has_left(self, s)) {
            value = &self->value[s];
            self->total_f -= value->f;
            self->total_g -= value->g;
            self->total_fg -= value->f * value->g;
            tsls_allele_probabilities_leave(self, s);
        }
    }
}

/* The backward pass, which takes the sums over the nodes with each allele
 * at each site as it goes. nf is the normalisation factors of the forward
 * pass, and Q has num_columns values for each site. */
static int WARN_UNUSED
tsls_allele_probabilities_backward(
    tsls_allele_probabilities_t *self, const double *nf, size_t num_columns, double *Q)
{
    int ret = 0;
    const tsls_index_t *index = self->index;
    const double *restrict position = index->sites_position;
    const double *restrict rho = self->recombination_probability;
    const double *restrict mu = self->mismatch_probability;
    const tsls_allele_t *restrict h = self->haplotype;
    const tsk_id_t num_sites = (tsk_id_t) index->num_sites;
    tsls_slot_tree_t *restrict tree = self->tree;
    tsls_slot_value_t *restrict value = self->value;
    const tsls_edge_t *restrict in;
    const double *sums;
    double *restrict row;
    tsk_tree_position_t tp;
    size_t num_returned = self->num_left;
    /* The sum over the nodes of the backward value times the emission, at
     * the site after this one */
    double next_total = 0;
    double num_alleles, match, a, shift, scale, emission, forward, backward, SF, below;
    double ancestral, total, error;
    tsk_size_t m;
    tsk_id_t site, j, parent;
    tsls_allele_t allele;
    int32_t s;
    bool valid, rebuild;

    tsk_tree_position_init(&tp, index->tree_sequence, 0);
    tsls_allele_probabilities_clear_tree(self);
    ret = seek_tree_position(&tp, position[num_sites - 1]);
    if (ret != 0) {
        goto out;
    }
    in = tsls_index_get_edges(index, tp.in.order);
    for (j = tp.in.start; j != tp.in.stop; j += tp.direction) {
        if (seek_edge_covers(&tp, &in[j], position[num_sites - 1])) {
            tsls_allele_probabilities_insert_edge_backward(
                self, in[j].parent, in[j].child);
        }
    }
    /* The backward values start at 1, and the f are those after the last
     * site, unless it is a break */
    rebuild = false;
    if (!self->is_break[num_sites - 1]) {
        tsls_allele_probabilities_load_snapshot(self, num_sites);
        rebuild = true;
    }
    for (s = 0; s < self->num_slots; s++) {
        value[s].g = 1;
        if (rebuild) {
            value[s].f = value[s].snap_value;
        }
    }
    self->min_entered = INFINITY;

    for (site = num_sites - 1; site >= 0; site--) {
        while (!(
            tp.interval.left <= position[site] && position[site] < tp.interval.right)) {
            valid = tsk_tree_position_prev(&tp);
            assert(valid);
            (void) valid;
            tsls_allele_probabilities_update_tree_backward(self, &tp, &num_returned);
        }
        if (site < num_sites - 1) {
            /* The transition from the site after this one */
            a = (1 - rho[site + 1]) / nf[site + 1];
            shift
                = rho[site + 1] * next_total
                  / (tsls_model_num_nodes(index, self->model, site + 1) * nf[site + 1]);
            scale = self->P * a;
            if (TSLS_SMALL_FRAME < scale && scale < TSLS_LARGE_FRAME
                && tsls_allele_probabilities_frame_is_exact(self, shift / scale)) {
                self->P = scale;
                self->S += shift / self->P;
            } else {
                for (s = 0; s < self->num_slots; s++) {
                    if (value[s].node != TSK_NULL) {
                        value[s].g = TSK_MAX(
                            a * (self->P * (value[s].g + self->S)) + shift, DBL_MIN);
                    }
                }
                self->P = 1;
                self->S = 0;
                self->min_entered = INFINITY;
                rebuild = true;
            }
        }
        num_alleles = (double) index->num_alleles[site];
        match = 1 - (num_alleles - 1) * mu[site];
        row = Q + (size_t) site * num_columns;
        if (self->is_break[site]) {
            tsls_allele_probabilities_load_snapshot(self, site);
            tsls_allele_probabilities_mark_mutations(self, site);
            a = 1 - rho[site];
            for (s = 0; s < self->num_slots; s++) {
                if (value[s].node != TSK_NULL) {
                    allele = tsls_allele_probabilities_node_allele(self, s, site);
                    emission
                        = emission_probability(allele, h[site], mu[site], num_alleles);
                    backward = TSK_MAX(self->P * (value[s].g + self->S), DBL_MIN);
                    forward = a
                                  * (self->pre_P[site]
                                      * (value[s].snap_value + self->pre_S[site]))
                              + self->pre_b[site];
                    forward = TSK_MAX(forward * emission / nf[site], DBL_MIN);
                    row[allele] += forward * backward;
                    value[s].f = value[s].snap_value;
                    value[s].g = emission * backward;
                }
            }
            self->P = 1;
            self->S = 0;
            self->min_entered = INFINITY;
            tsls_allele_probabilities_rebuild_sums(self);
            next_total = self->total_g;
        } else {
            if (rebuild) {
                tsls_allele_probabilities_rebuild_sums(self);
            }
            scale = self->frame_P[site] * self->P;
            SF = self->frame_S[site];
            /* The sum of the backward values, and whether it and the
             * probabilities of the alleles, which sum to 1, are known well
             * enough from the sums */
            total = self->P * (self->total_g + self->S * self->num_tree);
            error = tsls_allele_probabilities_sum_error(self);
            if (total > 0
                && self->P * (self->size_g + self->S * self->num_tree) * error
                       <= TSLS_ALLELE_PROBABILITIES_TOLERANCE * total
                && scale
                           * (self->size_fg + self->S * self->size_f + SF * self->size_g
                               + SF * self->S * self->num_tree)
                           * error
                       <= TSLS_ALLELE_PROBABILITIES_TOLERANCE) {
                /* The nodes below a mutation have its allele, apart from
                 * those below the mutations under it: what is below a
                 * mutation is taken from the allele of its parent, or from
                 * the ancestral state if it has none. A mutation whose node
                 * is in the tree has a parent whose node is. */
                ancestral = scale
                            * (self->total_fg + self->S * self->total_f
                                + SF * self->total_g + SF * self->S * self->num_tree);
                for (m = index->site_mutations_offset[site];
                    m < index->site_mutations_offset[site + 1]; m++) {
                    s = self->slot[index->mutation_node[m]];
                    if (s != -1) {
                        sums = tree[s].sums;
                        below = scale
                                * (sums[SUM_FG] + self->S * sums[SUM_F]
                                    + SF * sums[SUM_G] + SF * self->S * sums[SUM_N]);
                        row[index->mutation_derived_state[m]] += below;
                        parent = index->mutation_parent[m];
                        if (parent == TSK_NULL) {
                            ancestral -= below;
                        } else {
                            row[index->mutation_derived_state[parent]] -= below;
                        }
                    }
                }
                row[index->ancestral_state[site]] += ancestral;
            } else {
                /* From the values of the nodes, which are not negative */
                tsls_allele_probabilities_mark_mutations(self, site);
                total = 0;
                for (s = 0; s < self->num_slots; s++) {
                    if (value[s].node != TSK_NULL) {
                        forward = self->frame_P[site] * (value[s].f + SF);
                        backward = self->P * (value[s].g + self->S);
                        row[tsls_allele_probabilities_node_allele(self, s, site)]
                            += forward * backward;
                        total += backward;
                    }
                }
                if (self->num_updates > 0) {
                    /* The sums are of the nodes that are in the tree now */
                    tsls_allele_probabilities_rebuild_sums(self);
                }
            }
            self->P *= match;
            next_total = match * total;
        }
        if (tsls_model_is_conserving(self->model)) {
            /* A node that enters the tree before the next site to the left
             * can only recombine into this one. The transition takes x to
             * a x + shift, which is next_total / (n nf) when x is
             * next_total / n. */
            self->entering_value
                = next_total / tsls_model_num_nodes(index, self->model, site);
        }
        rebuild = false;
    }
out:
    tsk_tree_position_free(&tp);
    return ret;
}

/* Set probabilities[j * num_alleles + a] to the probability that site j
 * was copied from a node with allele a, given the haplotype and the
 * recombination and mismatch probability of each site, and
 * normalisation_factor to the normalisation factors of the forward
 * algorithm. num_alleles is at least the number of alleles of every site.
 * The probabilities of a site sum to 1, up to rounding. The memory that a
 * run needs is kept for the runs after it. */
int
tsls_allele_probabilities_run(tsls_allele_probabilities_t *self,
    const tsls_allele_t *haplotype, const double *recombination_probability,
    const double *mismatch_probability, tsk_size_t num_alleles,
    double *normalisation_factor, double *probabilities)
{
    int ret = 0;
    const tsls_index_t *index = self->index;
    size_t j;

    for (j = 0; j < index->num_sites; j++) {
        if (index->num_alleles[j] > num_alleles) {
            ret = TSLS_ERR_BAD_PARAM_VALUE;
            goto out;
        }
        ret = check_site_allele(index, (tsk_id_t) j, haplotype[j]);
        if (ret != 0) {
            goto out;
        }
    }
    if (index->num_sites > 0) {
        memset(probabilities, 0,
            index->num_sites * (size_t) num_alleles * sizeof(*probabilities));
        /* The inputs of the run, which are borrowed */
        self->haplotype = haplotype;
        self->recombination_probability = recombination_probability;
        self->mismatch_probability = mismatch_probability;
        self->snap_size = 0;
        self->num_left = 0;
        memset(self->is_break, 0, index->num_sites * sizeof(*self->is_break));
        ret = tsls_allele_probabilities_forward(self, normalisation_factor);
        if (ret != 0) {
            goto out;
        }
        ret = tsls_allele_probabilities_backward(
            self, normalisation_factor, (size_t) num_alleles, probabilities);
    }
out:
    self->haplotype = NULL;
    self->recombination_probability = NULL;
    self->mismatch_probability = NULL;
    return ret;
}
