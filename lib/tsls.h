#ifndef __TSLS_H__
#define __TSLS_H__

#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdbool.h>

/* No atomics on Windows for now */
#if defined(_WIN32)
#define TSLS_NO_ATOMICS 1
#endif

#if !defined(TSLS_NO_ATOMICS)
#include <stdatomic.h>
#define TSLS_ATOMIC(T) _Atomic T
#else
#define TSLS_ATOMIC(T) T
#endif

#include "tskit.h"
#include "err.h"

#define TSLS_MISSING_DATA (-1)

/* Special values in the likelihood array. A node with NULL_LIKELIHOOD
 * inherits the value of its nearest ancestor with a likelihood, and a node
 * that is NOT_IN_TREE is not in the current tree (it has no parent and no
 * children), and so is not a state of the HMM. */
#define NULL_LIKELIHOOD (-1)
#define NOT_IN_TREE     (-2)

#define NULL_NODE (-1)

/* Matcher flags */
#define TSLS_EXTENDED_CHECKS (1 << 0)

/* The likelihood models (see docs/likelihood_model.md), which differ in
 * the nodes that a recombination chooses among: all the nodes of the tree
 * sequence, of which those not in the tree are lost, or the nodes in the
 * tree at the site. */
#define TSLS_MODEL_ALL_NODES  0
#define TSLS_MODEL_TREE_NODES 1
#define TSLS_MODEL_CONSERVING 2

/* The default for tsls_viterbi_set_sparse_min_sites */
#define TSLS_DEFAULT_SPARSE_MIN_SITES 16

typedef int8_t tsls_allele_t;

/* The maximum number of distinct alleles at a site */
#define TSLS_MAX_ALLELES INT8_MAX

/* Allow the CPython accessor Hmm.total_memory to read the
 * current allocator usage accurately while other threads may be allocating.
 * Only total_size is atomic so it can be observed safely from the getter
 * without data races. */
typedef struct {
    size_t chunk_size; /* number of bytes per chunk */
    size_t top;        /* the offset of the next available byte in the current chunk */
    size_t current_chunk;           /* the index of the chunk currently being used */
    TSLS_ATOMIC(size_t) total_size; /* the total number of bytes allocated + overhead. */
    size_t total_allocated;         /* the total number of bytes allocated. */
    size_t num_chunks;              /* the number of memory chunks. */
    char **mem_chunks;              /* the memory chunks */
} tsls_blockalloc_t;

extern void tsls_blockalloc_print_state(tsls_blockalloc_t *self, FILE *out);
extern int tsls_blockalloc_reset(tsls_blockalloc_t *self);
extern int tsls_blockalloc_init(tsls_blockalloc_t *self, size_t chunk_size);
extern void *tsls_blockalloc_get(tsls_blockalloc_t *self, size_t size);
extern void tsls_blockalloc_free(tsls_blockalloc_t *self);

/* A node's Viterbi state before a change (see tsls_traceback_delta_t): its
 * cost and the site of its last change, and whether it was listed (the
 * TSLS_DELTA_LISTED bit of node). */
typedef struct {
    uint32_t node;
    int32_t site;
    double cost;
} tsls_traceback_entry_t;

#define TSLS_DELTA_LISTED (1u << 31)

/* The changes to the Viterbi state at a site, so that the traceback can
 * undo them moving right to left. Viterbi stores each listed node's cost
 * and the site at which it last changed; nodes inherit the state of their
 * nearest listed ancestor. The first num_transition entries hold the state
 * after the previous site of the nodes changed by the tree transitions
 * before this site, and the rest the state after the transitions of the
 * nodes changed by the site's update, each node at most once in each part.
 * See tsls_viterbi_run_traceback. */
typedef struct {
    int32_t num_transition;
    int32_t size;
    tsls_traceback_entry_t *entries;
} tsls_traceback_delta_t;

/* The states of the nodes before they changed at the current site of a
 * Viterbi run, which become the site's traceback delta (see
 * tsls_traceback_delta_t): the first num_transition entries are those of
 * the tree transitions before the site. A node is recorded at most once in
 * each part, which its stamp tells: a node whose stamp is current_stamp is
 * in the part being recorded. No part has the stamp 0. */
typedef struct {
    tsls_traceback_entry_t *entries;
    int size;
    int num_transition;
    uint32_t *stamp;
    uint32_t current_stamp;
    size_t num_nodes;
} tsls_recorder_t;

/* The children of each node of a tree, as doubly linked lists: the first
 * child of each node (or -1), and the next and previous siblings of each
 * child. Kept by the algorithms that draw a node at random among those in
 * part of a tree. */
typedef struct {
    tsk_id_t *first;
    tsk_id_t *next;
    tsk_id_t *prev;
} tsls_children_t;

/* The compressed output of the forward and backward algorithms. At each
 * site we store a list of (node, value) pairs: the value for a node in the
 * tree is the value of its nearest ancestor (including itself) in this list.
 */
typedef struct {
    size_t num_sites;
    double *normalisation_factor;
    tsk_size_t *num_values;
    tsk_id_t **nodes;
    double **values;
    /* For Viterbi, the recombination_required flag of each node */
    int8_t **flags;
    tsls_blockalloc_t allocator;
} tsls_compressed_matrix_t;

/* An edge in one of tskit's edge orders, with the one coordinate that
 * finding the first tree needs: right in insertion order (in which the
 * edges before a position all have left <= it), and left in removal
 * order. */
typedef struct {
    tsk_id_t parent;
    tsk_id_t child;
    double coordinate;
} tsls_edge_t;

/* Read-only data derived from a tree sequence for the HMM, which is built
 * once and can be shared between HMMs (including in different threads).
 * The tree sequence is borrowed, and must not be changed or freed while the
 * index is in use. */
typedef struct {
    const tsk_treeseq_t *tree_sequence;
    size_t num_nodes;
    size_t num_sites;
    size_t num_edges;
    const double *sites_position;
    double sequence_length;
    /* The integer encoding of the alleles: the number of alleles and the
     * ancestral state of each site */
    tsk_size_t *num_alleles;
    tsls_allele_t *ancestral_state;
    /* The number of nodes in the tree at each site: the nodes with a parent
     * or at least one child, which are the states of the HMM there */
    tsk_size_t *num_tree_nodes;
    /* The mutations at site j, in tskit order, are entries
     * site_mutations_offset[j] to site_mutations_offset[j + 1] of the
     * mutation_node, mutation_parent and mutation_derived_state arrays.
     * The parent of a mutation is the entry of the mutation that it
     * replaces, or TSK_NULL if it replaces the ancestral state: tskit
     * checks the parents of the mutation table when it builds the tree
     * sequence. */
    tsk_size_t *site_mutations_offset;
    tsk_id_t *mutation_node;
    tsk_id_t *mutation_parent;
    tsls_allele_t *mutation_derived_state;
    /* Entry j is edge edge_insertion_order[j] (edge_removal_order[j]) of
     * the edge table, so that the ranges of a tsk_tree_position_t index
     * these arrays directly */
    tsls_edge_t *insertion_edges;
    tsls_edge_t *removal_edges;
} tsls_index_t;

/* The state of a node that the walks up the tree read, kept together (in
 * 16 bytes, so that records don't straddle cache lines) so that each step
 * of a walk reads one record. */
typedef struct {
    tsk_id_t parent;
    /* The allelic state at the current site, if the node has a mutation
     * there (or is a root, during the sweeps) */
    tsls_allele_t allelic_state;
    int8_t recombination_required;
    int8_t unused;
    /* The node's flag in the traceback as of the last site stored, or -1
     * if it is not in the traceback's set */
    int8_t traceback_flag;
    /* The walks up the tree to the nearest node with a likelihood are
     * cached (see tsls_state_find_listed). A node with a likelihood has
     * cache_stamp TSLS_LISTED_STAMP, the largest value. An unlisted node
     * whose cache_stamp equals the state's has a listed_ancestor that leads,
     * by following listed_ancestor through unlisted nodes, to its nearest
     * ancestor with a likelihood, and every node between them on the path
     * has the current stamp too, so that listing one of them clears the
     * caches (see tsls_state_mark_listed). Stale stamps are smaller than the
     * state's, so a walk stops at the first node with cache_stamp >= the
     * state's, and incrementing the state's stamp clears every cache. */
    uint32_t cache_stamp;
    tsk_id_t listed_ancestor;
} tsls_node_t;

/* The mutations on a node at a site, as a range of preorder positions in
 * a numbered tree, with the mutation's derived state and its position in
 * the site's mutations (later mutations on the same node win). */
typedef struct {
    int32_t start;
    int32_t end;
    int32_t order;
    tsls_allele_t state;
} tsls_mutation_range_t;

/* The cache_stamp of a node with a likelihood (see tsls_node_t) */
#define TSLS_LISTED_STAMP UINT32_MAX

/* A node's likelihood. */
typedef struct {
    /* The node's likelihood, or NULL_LIKELIHOOD or NOT_IN_TREE */
    double value;
    /* For a node with a likelihood, in Viterbi, its nearest proper ancestor
     * with a likelihood (NULL_NODE for a root), set at the start of each
     * site (see tsls_viterbi_set_listed_ancestors) */
    tsk_id_t ancestor;
    /* In Viterbi, value is the cost the node last changed to, at site:
     * its cost now is that, lowered by any smaller ceiling since (see
     * tsls_viterbi_t), which is cached in current. In posterior sampling,
     * value is a negative log forward weight and site is the last sampled
     * recombination on the prefix ending at this node. */
    int32_t site;
    double current;
} tsls_likelihood_t;

/* What a Viterbi run can be asked for, apart from the probabilities. */
typedef struct {
    /* Give the nodes whose normalised values are below this the smallest
     * value, DBL_MIN. A node with a value below t has odds less than t of
     * being on an optimal path rather than the best node at the site, so any
     * path whose odds relative to the best path are at least t is kept (see
     * docs/likelihood_model.md). 0 turns it off. */
    double prune_threshold;
    /* Draw uniformly, with the seed, among the endpoint or predecessor
     * nodes tied for the best computed log cost at each decision of the
     * traceback. */
    bool sample_ties;
    uint64_t seed;
    /* Choose the tree medoid among tied nodes, then the smallest ID. Mutually
     * exclusive with sample_ties. */
    bool use_medoid;
} tsls_viterbi_options_t;

/* A sampled copying node and the site of the last recombination on its
 * prefix path, or start - 1 if that path has no recombination. */
typedef struct {
    tsk_id_t node, site;
} tsls_sample_link_t;

/* The tree at a position of a tree sequence and the values of its nodes,
 * which is what the algorithms have in common: each of them keeps one, and
 * moves it through the trees as it goes through the sites. The index is
 * borrowed.
 *
 * The tree is kept as the parent of each node and its number of children.
 * A value is kept for some of the nodes (the listed nodes, likelihood_nodes,
 * which include every root), and each of the others has the value of its
 * nearest listed ancestor: a likelihood in the forward and backward
 * algorithms, and a cost in Viterbi and when sampling a path. The walks to
 * that ancestor are cached (see tsls_node_t).
 *
 * The state is that of the tree at a site only during a run. Each run
 * starts by building the tree of its first site, and the tracebacks leave
 * the tree with other parents (see tsls_state_init_traceback_tree).
 *
 * It also has what every algorithm is given: the likelihood model, and the
 * probabilities of the run. The functions of the state use neither. */
typedef struct {
    int flags;
    const tsls_index_t *index;
    /* The likelihood model (TSLS_MODEL_ALL_NODES etc.) */
    int model;
    /* The probabilities of the current run at each site j, which are r_j
     * and mu_j in docs/likelihood_model.md: of a recombination on entering
     * the site, and of each allele other than the one copied. They are
     * borrowed for the run, and NULL between runs. */
    const double *recombination_probability;
    const double *mismatch_probability;
    size_t num_nodes;
    /* The per-node state, including the tree's parent links. There is an
     * entry more than the number of nodes, for the virtual root that the
     * roots of the traceback's tree have as their parent. */
    tsls_node_t *tree;
    tsls_likelihood_t *likelihood;
    /* The walk caches are valid on nodes whose cache_stamp equals this;
     * incrementing it clears them all (see tsls_state_clear_walk_caches) */
    uint32_t cache_stamp;
    /* The number of children of each node in the current tree */
    int32_t *num_children;
    /* The listed nodes */
    int num_likelihood_nodes;
    tsk_id_t *likelihood_nodes;
    /* Scratch: the nodes that a change of tree leaves with no edges, and
     * the nodes whose alleles are memoised at a site */
    tsk_id_t *likelihood_nodes_tmp;
} tsls_state_t;

/* The Viterbi algorithm of the Li and Stephens HMM on a tree sequence. The
 * index is borrowed, and must not be changed or freed while this is in use.
 * It holds the working memory of a run, and can be run any number of times,
 * with any probabilities and options. It is for one thread at a time. */
typedef struct {
    tsls_state_t state;
    /* A copy of the options of the current run, zeroed between runs */
    tsls_viterbi_options_t options;
    /* Viterbi works with costs, minus the logs of the odds (see
     * docs/likelihood_model.md): per site, the cost of switching relative
     * to staying, and the costs of the two emissions, less the smaller of
     * them (emission_base), so that both are at least 0. stay_cost is minus
     * the log of the staying probability, and start_cost minus the log of
     * the weight that a path starts with, which takes the place of staying
     * at the first site of a run; with emission_base they give the
     * normalisation factors of viterbi_matrix. */
    double *switch_cost;
    /* In the conserving model, the cost of the switch that a node makes
     * into the site when it is not in every tree since the site before,
     * relative to staying: at least 0 and at most switch_cost */
    double *forced_cost;
    double *match_cost;
    double *mismatch_cost;
    double *emission_base;
    double *stay_cost;
    double start_cost;
    /* At each site, record a node with the maximum likelihood. */
    tsk_id_t *max_likelihood_node;
    tsls_traceback_delta_t *traceback;
    /* Scratch buffer for the recombination flags of the list at a site */
    int8_t *traceback_flags_tmp;
    /* Viterbi state. best_cost is the minimum cost after the last site
     * processed, last_site. Per site, the ceiling is the cost of switching
     * into the site (best_cost + switch_cost), and ceiling_pse the last
     * earlier site with a strictly smaller ceiling (-1 if none); a stack of
     * the strictly increasing ceilings back from the last site gives
     * these (see tsls_viterbi_push_ceiling). */
    double best_cost;
    tsk_id_t last_site;
    /* The window of sites being processed: its first site, and the site
     * after its last */
    tsk_id_t start_site;
    tsk_id_t end_site;
    /* At the current site, the next site's ceiling if nodes that cost at
     * least that are treated as equivalent (see
     * tsls_viterbi_equivalent_costs), and infinity otherwise */
    double dead_cost;
    /* The cost above the best at which a node is pruned (infinite if the
     * prune threshold is 0), and the most that a node can cost above the
     * best: that of the value DBL_MIN */
    double prune_cost;
    double floor_cost;
    double *ceiling;
    int32_t *ceiling_pse;
    /* In the conserving model, the least cost of the nodes that have left
     * the tree since the last site, and the node that has it: the ceiling
     * of the next site is the smaller of best_cost + switch_cost and
     * left_cost + forced_cost. forced_source is the node for each site
     * whose ceiling is the second of these, and NULL_NODE for the others:
     * a switch into the site is from it, and not from the best node. */
    double left_cost;
    tsk_id_t left_node;
    tsk_id_t *forced_source;
    int32_t *ceiling_stack_site;
    double *ceiling_stack_value;
    int ceiling_stack_size;
    /* The changes at the current site, for its traceback delta */
    tsls_recorder_t recorder;
    /* The child lists of the traceback's tree, for tie resolution: a
     * view of first_child, subtree_end and preorder_node, which the
     * numbering has finished with by then */
    tsls_children_t children;
    /* Sparse Viterbi sites (see tsls_viterbi_number_tree and
     * tsls_viterbi_process_site_sparse). A tree is numbered if it has at
     * least sparse_min_sites sites left. Then preorder[u] is the position of
     * u in a preorder traversal of the part of the tree that the sites need
     * (-1 for other nodes), the numbered nodes in u's subtree are the range
     * [preorder[u], subtree_end[u]), preorder_node is the inverse, and
     * listed_bits marks the positions of the listed nodes. numbered lists
     * the numbered nodes, so that the next numbering can unset them, and
     * first_child is workspace. Each remaining site's mutations, as
     * preorder ranges, are sorted in ranges[range_offset[site]] to
     * ranges[range_offset[site + 1]], and a site's alleles are found as
     * segments of the preorder positions. */
    bool tree_numbered;
    tsk_id_t tree_end_site;
    int sparse_min_sites;
    int32_t num_numbered;
    int32_t *preorder;
    int32_t *subtree_end;
    tsk_id_t *preorder_node;
    tsk_id_t *numbered;
    tsk_id_t *first_child;
    uint64_t *listed_bits;
    /* The position of each listed node in likelihood_nodes */
    int32_t *list_position;
    tsls_mutation_range_t *ranges;
    size_t max_ranges;
    int32_t *range_offset;
    int32_t *range_stack;
    int32_t *segment_start;
    tsls_allele_t *segment_allele;
    /* The nodes touched at the current and previous sparse sites, which
     * are coalesced, and the list's length after the last compaction */
    tsk_id_t *touched;
    tsk_id_t *prev_touched;
    int num_touched;
    int num_prev_touched;
    int compact_size;
    /* Whether current may be out of date for some listed nodes (it is only
     * kept up to date for the nodes that sparse sites touch) */
    bool currents_stale;
    /* The number of sites of the last Viterbi run that were sparse */
    size_t num_sparse_sites;
    /* Statistics of the last Viterbi run: over the sites processed, the total and
     * maximum length of the likelihood list after each site, and the total
     * number of nodes whose values were computed (site_num_updated, set by
     * each site's processing) */
    size_t stats_num_sites;
    size_t stats_total_values;
    size_t stats_max_values;
    size_t stats_total_updated;
    size_t site_num_updated;
    tsls_blockalloc_t traceback_allocator;
    size_t total_traceback_size;
    /* The total number of entries in the traceback deltas */
    size_t total_delta_size;
    /* Scratch buffer for values */
    double *values_tmp;
    size_t traceback_block_size;
    size_t traceback_realloc_size;
} tsls_viterbi_t;

/* The forward algorithm, which gives the likelihood of each node at each
 * site given the alleles of a haplotype up to the site. The index is
 * borrowed. It holds the working memory of a run, and is for one thread at
 * a time. */
typedef struct {
    tsls_state_t state;
    /* The number of nodes in the subtree below each node, including itself.
     * A count of nodes is 32 bits, as the id of a node is. */
    int32_t *num_below;
    /* The number of nodes in the tree that inherit each likelihood value */
    int32_t *num_inheriting;
} tsls_forward_t;

/* The backward algorithm: as tsls_forward_t, for the alleles after each
 * site. A backward run is given the normalisation factors of a forward
 * run, which has to be of the same haplotype and probabilities, with the
 * same model. */
typedef struct {
    tsls_state_t state;
    int32_t *num_below;
    int32_t *num_inheriting;
} tsls_backward_t;

/* Samples a copying path from its posterior distribution given a
 * haplotype: a forward pass that draws, at each site, the node that a
 * path switches from if it switches into the site, and a traceback that
 * follows the draws. The values of the nodes are minus the logs of the
 * forward weights. The index is borrowed. It holds the working memory of a
 * run, and is for one thread at a time. */
typedef struct {
    tsls_state_t state;
    /* The seed of the draws of the current run */
    uint64_t seed;
    /* The window of sites of the run, and the last site processed */
    tsk_id_t start_site;
    tsk_id_t end_site;
    tsk_id_t last_site;
    int32_t *num_below;
    int32_t *num_inheriting;
    /* A node is drawn among those that inherit a value by going down the
     * tree from the node that has it. stamp_site[u] is the site at which
     * num_inheriting[u] was last set for a node u with no value of its
     * own: at other sites the whole of its subtree inherits. */
    tsls_children_t children;
    tsk_id_t *stamp_site;
    /* One predecessor per site in the window: all destinations have the
     * same conditional predecessor distribution on recombination. end is
     * the node drawn at the last site, and left is drawn from the nodes
     * that have left the tree since the last site, whose total weight is
     * minus the log of left_cost. */
    tsls_sample_link_t *predecessor;
    tsls_sample_link_t end, left;
    double left_cost;
    double log_likelihood;
} tsls_path_sampler_t;

/* A node has a slot of a tsls_allele_probabilities_t while it is in the
 * tree. This is what a walk to the root reads for the node in a slot. */
typedef struct {
    /* The sums of 1, f, g and f * g over the nodes below the node,
     * including itself */
    double sums[4];
    /* The slot of the parent, or -1 */
    int32_t parent;
    int32_t num_children;
} tsls_slot_tree_t;

/* The rest of the state of the node in a slot */
typedef struct {
    /* The node in the slot, or TSK_NULL if it is free */
    tsk_id_t node;
    /* The y of the forward and backward values. The forward pass uses f. */
    double f;
    double g;
    /* The node's value in the snapshot snap_key */
    double snap_value;
    tsk_id_t snap_key;
    /* The node's allele at allele_site */
    tsk_id_t allele_site;
    tsls_allele_t allele;
    /* The last change of tree at which the node was left with no edges */
    uint32_t isolated_at;
    /* The number of children not yet added to the node's sums */
    int32_t pending;
} tsls_slot_value_t;

/* The state of the two passes that give the probability of each allele at
 * each site of a haplotype (see tsls_allele_probabilities_run, and the
 * method in hmm.c). The index is borrowed. */
typedef struct {
    const tsls_index_t *index;
    /* The likelihood model (TSLS_MODEL_ALL_NODES etc.) */
    int model;
    /* For the conserving model: the sum of the forward values of the nodes
     * that have left the tree since the last site, and the backward value
     * that a node has when it enters the tree (0 in the other models) */
    double left_total;
    double entering_value;
    /* The inputs of the current run, which are borrowed and are NULL
     * between runs */
    const tsls_allele_t *haplotype;
    const double *recombination_probability;
    const double *mismatch_probability;
    /* The slot of each node, or -1 if it is not in the tree */
    int32_t *slot;
    /* The f of the nodes that the forward pass saw leave the tree, for
     * when they come back in the backward pass */
    double *returning;
    tsls_slot_tree_t *tree;
    tsls_slot_value_t *value;
    int32_t *free_slots;
    /* The slots of the nodes left with no edges by the removals of a
     * change of tree: they have left the tree unless an edge is inserted
     * for them */
    int32_t *isolated;
    int32_t *stack;
    int32_t num_slots;
    int32_t num_free;
    int32_t num_isolated;
    uint32_t tree_change;
    /* The number of nodes in the tree, and the sums of f, g and f * g
     * over them */
    double num_tree;
    double total_f;
    double total_g;
    double total_fg;
    /* What the sums can have lost to rounding: the sums of |f|, |g| and
     * |f * g| over the nodes that have been in the tree since the sums
     * were last set from the values of the nodes, which no sum over some
     * of those nodes has been larger than, and the number of changes made
     * to the sums since then (see tsls_allele_probabilities_sum_error) */
    double size_f;
    double size_g;
    double size_fg;
    size_t num_updates;
    /* The least y of the nodes that have entered the tree since the values
     * of the nodes were last computed one by one, or infinity if none
     * has: their values are the smallest beside S (see
     * tsls_allele_probabilities_frame_is_exact) */
    double min_entered;
    /* The current frame */
    double P;
    double S;
    /* The frame of the forward values at each site */
    double *frame_P;
    double *frame_S;
    /* For each break, the frame before it and the recombination term */
    bool *is_break;
    double *pre_P;
    double *pre_S;
    double *pre_b;
    /* The snapshot before the break at site j is entries snap_start[j] to
     * snap_end[j] of snap_nodes and snap_values. Snapshot num_sites is of
     * the y after the last site, if it is not a break. */
    size_t *snap_start;
    size_t *snap_end;
    tsk_id_t *snap_nodes;
    double *snap_values;
    size_t snap_size;
    size_t snap_capacity;
    /* The nodes that leave the tree in the forward pass, with the left
     * end of the tree that they are not in and their y */
    double *leave_position;
    tsk_id_t *leave_node;
    double *leave_value;
    size_t num_left;
    size_t leave_capacity;
} tsls_allele_probabilities_t;

int tsls_compressed_matrix_alloc(
    tsls_compressed_matrix_t *self, size_t num_sites, size_t block_size);
int tsls_compressed_matrix_free(tsls_compressed_matrix_t *self);
size_t tsls_compressed_matrix_get_total_values(const tsls_compressed_matrix_t *self);

/* Initialise the index for the specified tree sequence. If alleles is NULL,
 * the alleles are numbered at each site as tskit does (the ancestral state
 * is 0 and derived states are numbered in order of first appearance), with
 * at least two alleles at each site. Otherwise alleles is the concatenation
 * of a list of alleles for each site, num_site_alleles[j] of them for site
 * j, and each state is its index in its site's list. */
int tsls_index_init(tsls_index_t *self, const tsk_treeseq_t *tree_sequence,
    const char **alleles, const tsk_size_t *num_site_alleles);
int tsls_index_free(tsls_index_t *self);

/* Each of the algorithms below is initialised for an index, which must
 * outlive it, and a likelihood model (TSLS_MODEL_ALL_NODES etc.), and is
 * then run any number of times. A run is given the probability of a
 * recombination on entering each site, and of each allele other than the
 * one copied at each site (r_j and mu_j in docs/likelihood_model.md), in
 * arrays with an entry for each site that are borrowed for the run. An
 * object is for one thread at a time, and objects in different threads can
 * share an index. */

int tsls_viterbi_alloc(
    tsls_viterbi_t *self, const tsls_index_t *index, int model, int flags);
int tsls_viterbi_free(tsls_viterbi_t *self);
int tsls_viterbi_set_sparse_min_sites(tsls_viterbi_t *self, int min_sites);
/* Find a most likely copying path for the haplotype over the sites
 * [start, end). The path's segments are listed from right to left.
 * path_left_min and path_left_max give, for each segment, the first and
 * last positions that its left end can move to without changing the
 * likelihood of the path. If options is NULL, nothing is pruned and ties
 * are not sampled. If output is not NULL, the normalised values and
 * recombination_required flags stored in the traceback at each site are
 * also stored in output, with the maximum likelihood (before
 * normalisation) as the normalisation factor. */
int tsls_viterbi_run(tsls_viterbi_t *self, const tsls_allele_t *haplotype,
    const double *recombination_probability, const double *mismatch_probability,
    const tsls_viterbi_options_t *options, tsk_id_t start, tsk_id_t end,
    tsls_allele_t *matched_haplotype, size_t *path_length, double *path_left,
    double *path_right, tsk_id_t *path_parent, double *path_left_min,
    double *path_left_max, tsls_compressed_matrix_t *output);
/* Statistics of the last run, and the memory of the traceback, which is
 * kept from run to run */
double tsls_viterbi_get_mean_num_values(const tsls_viterbi_t *self);
double tsls_viterbi_get_mean_num_updated(const tsls_viterbi_t *self);
double tsls_viterbi_get_mean_traceback_size(tsls_viterbi_t *self);
double tsls_viterbi_get_mean_delta_size(const tsls_viterbi_t *self);
size_t tsls_viterbi_get_total_memory(tsls_viterbi_t *self);
int tsls_viterbi_release_memory(tsls_viterbi_t *self);
int tsls_viterbi_print_state(tsls_viterbi_t *self, FILE *out);

int tsls_path_sampler_alloc(
    tsls_path_sampler_t *self, const tsls_index_t *index, int model, int flags);
int tsls_path_sampler_free(tsls_path_sampler_t *self);
/* Draw a copying path for the haplotype over the sites [start, end) with
 * probability equal to its posterior probability. The draws are a function
 * of the seed. The path's segments are listed from right to left, and
 * log_likelihood is set to the log of the likelihood of the haplotype. */
int tsls_path_sampler_run(tsls_path_sampler_t *self, const tsls_allele_t *haplotype,
    const double *recombination_probability, const double *mismatch_probability,
    uint64_t seed, tsk_id_t start, tsk_id_t end, tsls_allele_t *matched_haplotype,
    size_t *path_length, double *path_left, double *path_right, tsk_id_t *path_parent,
    double *log_likelihood);

int tsls_forward_alloc(
    tsls_forward_t *self, const tsls_index_t *index, int model, int flags);
int tsls_forward_free(tsls_forward_t *self);
int tsls_forward_run(tsls_forward_t *self, const tsls_allele_t *haplotype,
    const double *recombination_probability, const double *mismatch_probability,
    tsls_compressed_matrix_t *output);

int tsls_backward_alloc(
    tsls_backward_t *self, const tsls_index_t *index, int model, int flags);
int tsls_backward_free(tsls_backward_t *self);
/* forward_normalisation_factor is the normalisation factors of the output
 * of tsls_forward_run for the same haplotype, probabilities and model. */
int tsls_backward_run(tsls_backward_t *self, const tsls_allele_t *haplotype,
    const double *recombination_probability, const double *mismatch_probability,
    const double *forward_normalisation_factor, tsls_compressed_matrix_t *output);

/* Initialise for the specified index, which must outlive it, and likelihood
 * model (TSLS_MODEL_ALL_NODES etc.). An object is for one thread at a time,
 * and objects in different threads can share an index. */
int tsls_allele_probabilities_alloc(
    tsls_allele_probabilities_t *self, const tsls_index_t *index, int model);
int tsls_allele_probabilities_free(tsls_allele_probabilities_t *self);
/* Set probabilities[j * num_alleles + a] to the probability that site j of
 * the haplotype was copied from a node with allele a, given the alleles of
 * the haplotype, and normalisation_factor[j] to the normalisation factor of
 * the forward algorithm at site j. The probabilities and
 * normalisation_factor have an entry for each site. num_alleles is at least the number
 * of alleles of every site. The memory of a run is kept for the runs after it. */
int tsls_allele_probabilities_run(tsls_allele_probabilities_t *self,
    const tsls_allele_t *haplotype, const double *recombination_probability,
    const double *mismatch_probability, tsk_size_t num_alleles,
    double *normalisation_factor, double *probabilities);

#define tsls_safe_free(pointer)                                                         \
    do {                                                                                \
        if (pointer != NULL) {                                                          \
            free(pointer);                                                              \
        }                                                                               \
    } while (0)

#endif /* __TSLS_H__ */
