/* Tests of the C library. Every case in the library is run here, apart
 * from failures to allocate memory, and the results are checked against a
 * matrix-based reference implementation of the model (as in the Python
 * tests, which test the algorithms on a wider range of examples). */

#include "tsls.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <CUnit/Basic.h>

static FILE *_devnull;

/* The rates of a run and the options of a Viterbi run, as the tests pass
 * them around. */
typedef struct {
    const double *recombination_probability;
    const double *mismatch_probability;
    double prune_threshold;
    uint64_t seed;
    bool sample_ties;
} params_t;

static int
viterbi_run(tsls_viterbi_t *viterbi, const params_t *params, tsk_id_t start,
    tsk_id_t end, const tsls_allele_t *h, tsls_allele_t *match, size_t *path_length,
    double *left, double *right, tsk_id_t *parent, double *left_min, double *left_max,
    tsls_compressed_matrix_t *output)
{
    tsls_viterbi_options_t options = { .prune_threshold = params->prune_threshold,
        .sample_ties = params->sample_ties,
        .seed = params->seed };

    return tsls_viterbi_run(viterbi, h, params->recombination_probability,
        params->mismatch_probability, &options, start, end, match, path_length, left,
        right, parent, left_min, left_max, output);
}

static int
path_sampler_run(tsls_path_sampler_t *path_sampler, const params_t *params,
    tsk_id_t start, tsk_id_t end, const tsls_allele_t *h, tsls_allele_t *match,
    size_t *path_length, double *left, double *right, tsk_id_t *parent,
    double *log_likelihood)
{
    return tsls_path_sampler_run(path_sampler, h, params->recombination_probability,
        params->mismatch_probability, params->seed, start, end, match, path_length, left,
        right, parent, log_likelihood);
}

static int
forward_run(tsls_forward_t *forward, const params_t *params, const tsls_allele_t *h,
    tsls_compressed_matrix_t *output)
{
    return tsls_forward_run(forward, h, params->recombination_probability,
        params->mismatch_probability, output);
}

static int
backward_run(tsls_backward_t *backward, const params_t *params, const tsls_allele_t *h,
    const double *forward_normalisation_factor, tsls_compressed_matrix_t *output)
{
    return tsls_backward_run(backward, h, params->recombination_probability,
        params->mismatch_probability, forward_normalisation_factor, output);
}

/* A forest over [0, 10): roots 3 (above 0 and 1) and 4 (above 2) on [0, 5),
 * joined by node 6 on [5, 10). Node 5 is isolated. If extra_site is true,
 * add a fifth site with no mutations. */
static void
build_forest_ts(tsk_treeseq_t *ts, bool extra_site)
{
    int ret;
    int j;
    double time[] = { 0, 0, 0, 1, 2, 4, 3 };
    tsk_table_collection_t tables;

    ret = tsk_table_collection_init(&tables, 0);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    tables.sequence_length = 10;
    for (j = 0; j < 7; j++) {
        tsk_node_table_add_row(&tables.nodes, time[j] == 0 ? TSK_NODE_IS_SAMPLE : 0,
            time[j], TSK_NULL, TSK_NULL, NULL, 0);
    }
    tsk_edge_table_add_row(&tables.edges, 0, 10, 3, 0, NULL, 0);
    tsk_edge_table_add_row(&tables.edges, 0, 10, 3, 1, NULL, 0);
    tsk_edge_table_add_row(&tables.edges, 0, 10, 4, 2, NULL, 0);
    tsk_edge_table_add_row(&tables.edges, 5, 10, 6, 3, NULL, 0);
    tsk_edge_table_add_row(&tables.edges, 5, 10, 6, 4, NULL, 0);
    tsk_site_table_add_row(&tables.sites, 1, "A", 1, NULL, 0);
    tsk_site_table_add_row(&tables.sites, 3, "C", 1, NULL, 0);
    tsk_site_table_add_row(&tables.sites, 6, "G", 1, NULL, 0);
    tsk_site_table_add_row(&tables.sites, 8, "A", 1, NULL, 0);
    tsk_mutation_table_add_row(
        &tables.mutations, 0, 3, TSK_NULL, TSK_UNKNOWN_TIME, "C", 1, NULL, 0);
    tsk_mutation_table_add_row(
        &tables.mutations, 0, 2, TSK_NULL, TSK_UNKNOWN_TIME, "G", 1, NULL, 0);
    tsk_mutation_table_add_row(
        &tables.mutations, 1, 4, TSK_NULL, TSK_UNKNOWN_TIME, "A", 1, NULL, 0);
    tsk_mutation_table_add_row(
        &tables.mutations, 2, 0, TSK_NULL, TSK_UNKNOWN_TIME, "A", 1, NULL, 0);
    tsk_mutation_table_add_row(
        &tables.mutations, 3, 6, TSK_NULL, TSK_UNKNOWN_TIME, "T", 1, NULL, 0);
    tsk_mutation_table_add_row(
        &tables.mutations, 3, 1, TSK_NULL, TSK_UNKNOWN_TIME, "A", 1, NULL, 0);
    if (extra_site) {
        tsk_site_table_add_row(&tables.sites, 9, "T", 1, NULL, 0);
    }
    ret = tsk_table_collection_sort(&tables, NULL, 0);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsk_treeseq_init(
        ts, &tables, TSK_TS_INIT_BUILD_INDEXES | TSK_TS_INIT_COMPUTE_MUTATION_PARENTS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    tsk_table_collection_free(&tables);
}

static const char *acgt[] = { "A", "C", "G", "T" };
static double rho[] = { 0.01, 0.01, 0.01, 0.01, 0.01 };
static double mu[] = { 0.01, 0.01, 0.01, 0.01, 0.01 };

static tsls_allele_t
acgt_code(char state)
{
    return state == 'A' ? 0 : state == 'C' ? 1 : state == 'G' ? 2 : 3;
}

#define MAX_TEST_SITES 64

/* The same list of alleles at every site, as tsls_index_init takes it */
typedef struct {
    const char *alleles[MAX_TEST_SITES * (TSLS_MAX_ALLELES + 1)];
    tsk_size_t num_alleles[MAX_TEST_SITES];
} site_alleles_t;

static void
set_site_alleles(
    site_alleles_t *self, const char **alleles, tsk_size_t n, tsk_size_t num_sites)
{
    tsk_size_t j, k;

    CU_ASSERT_FATAL(num_sites <= MAX_TEST_SITES);
    CU_ASSERT_FATAL(n <= TSLS_MAX_ALLELES + 1);
    for (j = 0; j < num_sites; j++) {
        self->num_alleles[j] = n;
        for (k = 0; k < n; k++) {
            self->alleles[j * n + k] = alleles[k % 4];
        }
    }
}

static int
index_init_acgt(tsls_index_t *index, const tsk_treeseq_t *ts)
{
    static site_alleles_t site_alleles;

    set_site_alleles(&site_alleles, acgt, 4, tsk_treeseq_get_num_sites(ts));
    return tsls_index_init(index, ts, site_alleles.alleles, site_alleles.num_alleles);
}

static void
test_allele_encoding(void)
{
    int ret;
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsk_size_t j;
    tsk_size_t num_parents = 0;
    tsk_mutation_t *mutation;
    site_alleles_t site_alleles;
    const char *too_few[] = { "A", "C" };
    const char *duplicate[] = { "A", "C", "G", "T", "A" };
    /* Sites are A -> C, G; C -> A; G -> A; A -> T, A; T. Every site has at
     * least two alleles. */
    tsk_size_t site_num_alleles[] = { 3, 2, 2, 2, 2 };
    /* A different list at each site, including alleles that aren't in the
     * tree sequence, and a site with one allele. */
    const char *per_site[] = { "G", "C", "A", "C", "A", "T", "G", "A", "A", "T", "T" };
    tsk_size_t per_site_num_alleles[] = { 3, 3, 2, 2, 1 };
    tsls_allele_t per_site_ancestral[] = { 2, 0, 0, 0, 0 };

    build_forest_ts(&ts, true);

    ret = index_init_acgt(&index, &ts);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    for (j = 0; j < tsk_treeseq_get_num_sites(&ts); j++) {
        CU_ASSERT_EQUAL(index.num_alleles[j], 4);
        CU_ASSERT_EQUAL(index.ancestral_state[j],
            acgt_code(ts.tables->sites
                    .ancestral_state[ts.tables->sites.ancestral_state_offset[j]]));
    }
    for (j = 0; j < tsk_treeseq_get_num_mutations(&ts); j++) {
        mutation = &ts.site_mutations_mem[j];
        CU_ASSERT_EQUAL(index.mutation_node[mutation->id], mutation->node);
        CU_ASSERT_EQUAL(index.mutation_parent[mutation->id], mutation->parent);
        num_parents += mutation->parent != TSK_NULL;
        CU_ASSERT_EQUAL(index.mutation_derived_state[mutation->id],
            acgt_code(mutation->derived_state[0]));
    }
    /* Some of the mutations are above others */
    CU_ASSERT(num_parents > 0);
    for (j = 0; j < tsk_treeseq_get_num_sites(&ts); j++) {
        CU_ASSERT_EQUAL(
            index.site_mutations_offset[j + 1] - index.site_mutations_offset[j],
            ts.site_mutations_length[j]);
    }
    tsls_index_free(&index);

    /* Numbered from the tree sequence, as in tskit */
    ret = tsls_index_init(&index, &ts, NULL, NULL);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    for (j = 0; j < tsk_treeseq_get_num_sites(&ts); j++) {
        CU_ASSERT_EQUAL(index.num_alleles[j], site_num_alleles[j]);
        CU_ASSERT_EQUAL(index.ancestral_state[j], 0);
    }
    /* At the last site, the mutation to A is a back mutation */
    for (j = 0; j < ts.site_mutations_length[3]; j++) {
        mutation = &ts.site_mutations[3][j];
        CU_ASSERT_EQUAL(index.mutation_derived_state[mutation->id],
            mutation->derived_state[0] == 'A' ? 0 : 1);
    }
    tsls_index_free(&index);

    /* A different list of alleles at each site */
    ret = tsls_index_init(&index, &ts, per_site, per_site_num_alleles);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    for (j = 0; j < tsk_treeseq_get_num_sites(&ts); j++) {
        CU_ASSERT_EQUAL(index.num_alleles[j], per_site_num_alleles[j]);
        CU_ASSERT_EQUAL(index.ancestral_state[j], per_site_ancestral[j]);
    }
    /* Site 0's mutations are to C (1) and G (0) */
    for (j = 0; j < ts.site_mutations_length[0]; j++) {
        mutation = &ts.site_mutations[0][j];
        CU_ASSERT_EQUAL(index.mutation_derived_state[mutation->id],
            mutation->derived_state[0] == 'C' ? 1 : 0);
    }
    tsls_index_free(&index);

    set_site_alleles(&site_alleles, too_few, 2, tsk_treeseq_get_num_sites(&ts));
    ret = tsls_index_init(&index, &ts, site_alleles.alleles, site_alleles.num_alleles);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_UNKNOWN_ALLELE);
    tsls_index_free(&index);

    set_site_alleles(&site_alleles, duplicate, 5, tsk_treeseq_get_num_sites(&ts));
    ret = tsls_index_init(&index, &ts, site_alleles.alleles, site_alleles.num_alleles);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_DUPLICATE_ALLELE);
    tsls_index_free(&index);

    set_site_alleles(
        &site_alleles, acgt, TSLS_MAX_ALLELES + 1, tsk_treeseq_get_num_sites(&ts));
    ret = tsls_index_init(&index, &ts, site_alleles.alleles, site_alleles.num_alleles);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_TOO_MANY_ALLELES);
    tsls_index_free(&index);

    tsk_treeseq_free(&ts);
}

static void
test_forest_matching(void)
{
    int ret;
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_viterbi_t viterbi;
    tsls_forward_t forward;
    tsls_backward_t backward;
    tsls_compressed_matrix_t fm, bm;
    /* The haplotype of node 1: C (under 3), C (ancestral), G, A (back mutation) */
    tsls_allele_t h[] = { 1, 1, 2, 0 };
    tsls_allele_t match[4];
    double left[4], right[4], left_min[4], left_max[4];
    tsk_id_t parent[4];
    size_t path_length, j, k, l;
    double total;
    params_t params = { rho, mu, 0, 0, false };

    build_forest_ts(&ts, false);
    ret = index_init_acgt(&index, &ts);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_viterbi_alloc(
        &viterbi, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_forward_alloc(
        &forward, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_backward_alloc(
        &backward, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);

    ret = viterbi_run(&viterbi, &params, 0, 4, h, match, &path_length, left, right,
        parent, left_min, left_max, NULL);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_EQUAL(path_length, 1);
    CU_ASSERT_EQUAL(parent[0], 1);
    CU_ASSERT_EQUAL(left[0], 0);
    CU_ASSERT_EQUAL(right[0], 10);
    for (j = 0; j < 4; j++) {
        CU_ASSERT_EQUAL(match[j], h[j]);
    }
    CU_ASSERT(tsls_viterbi_get_mean_traceback_size(&viterbi) > 0);
    CU_ASSERT(tsls_viterbi_get_total_memory(&viterbi) > 0);
    tsls_viterbi_print_state(&viterbi, _devnull);

    /* A window within the right tree, which is found by seeking backwards */
    ret = viterbi_run(&viterbi, &params, 2, 4, h, match, &path_length, left, right,
        parent, left_min, left_max, NULL);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_EQUAL(path_length, 1);
    CU_ASSERT_EQUAL(parent[0], 1);
    CU_ASSERT_EQUAL(left[0], 6);
    CU_ASSERT_EQUAL(right[0], 10);

    ret = viterbi_run(&viterbi, &params, 2, 1, h, match, &path_length, left, right,
        parent, left_min, left_max, NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_SITE_RANGE);

    /* Viterbi with the values recorded */
    ret = tsls_compressed_matrix_alloc(&fm, 4, 1024);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = viterbi_run(&viterbi, &params, 0, 4, h, match, &path_length, left, right,
        parent, left_min, left_max, &fm);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_EQUAL(path_length, 1);
    CU_ASSERT_EQUAL(parent[0], 1);
    for (j = 0; j < 4; j++) {
        CU_ASSERT(fm.num_values[j] > 0);
        CU_ASSERT(fm.flags[j] != NULL);
        CU_ASSERT(fm.normalisation_factor[j] > 0);
    }
    tsls_compressed_matrix_free(&fm);

    ret = tsls_compressed_matrix_alloc(&fm, 4, 1024);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_compressed_matrix_alloc(&bm, 4, 1024);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = forward_run(&forward, &params, h, &fm);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = backward_run(&backward, &params, h, fm.normalisation_factor, &bm);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT(tsls_compressed_matrix_get_total_values(&fm) > 0);

    /* The Python tests check the values against a matrix-based
     * implementation; here we just check that the outputs are populated. */
    for (j = 0; j < 4; j++) {
        CU_ASSERT(fm.normalisation_factor[j] > 0);
        total = 0;
        for (k = 0; k < fm.num_values[j]; k++) {
            for (l = 0; l < bm.num_values[j]; l++) {
                if (fm.nodes[j][k] == bm.nodes[j][l]) {
                    total += fm.values[j][k] * bm.values[j][l];
                }
            }
        }
        CU_ASSERT(total > 0);
    }
    tsls_compressed_matrix_free(&fm);
    tsls_compressed_matrix_free(&bm);

    tsls_viterbi_free(&viterbi);
    tsls_forward_free(&forward);
    tsls_backward_free(&backward);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

static void
test_bad_inputs(void)
{
    int ret;
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_viterbi_t viterbi;
    tsls_forward_t forward;
    tsls_backward_t backward;
    tsls_compressed_matrix_t cm;
    double zero_mu[] = { 0, 0, 0, 0 };
    double norm[] = { 1, 1, 0, 1 };
    tsls_allele_t h[] = { 1, 1, 2, 0 };
    tsls_allele_t bad_h[] = { 1, 4, 2, 0 };
    tsls_allele_t impossible_h[] = { 3, 3, 3, 3 };
    tsls_allele_t match[4];
    double left[4], right[4], left_min[4], left_max[4];
    tsk_id_t parent[4];
    size_t path_length;
    params_t params = { rho, zero_mu, 0, 0, false };
    params_t bad_params;
    double bad_thresholds[] = { -0.1, 1.1, NAN };
    size_t j;

    build_forest_ts(&ts, false);
    ret = index_init_acgt(&index, &ts);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_viterbi_alloc(&viterbi, &index, TSLS_MODEL_ALL_NODES, 0);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_forward_alloc(&forward, &index, TSLS_MODEL_ALL_NODES, 0);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_backward_alloc(&backward, &index, TSLS_MODEL_ALL_NODES, 0);
    CU_ASSERT_EQUAL_FATAL(ret, 0);

    ret = viterbi_run(&viterbi, &params, 0, 4, bad_h, match, &path_length, left, right,
        parent, left_min, left_max, NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_HAPLOTYPE_ALLELE);
    ret = viterbi_run(&viterbi, &params, 0, 4, impossible_h, match, &path_length, left,
        right, parent, left_min, left_max, NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_MATCH_IMPOSSIBLE_EXTREME_MUTATION_PROBA);

    ret = tsls_compressed_matrix_alloc(&cm, 4, 1024);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = forward_run(&forward, &params, impossible_h, &cm);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_MATCH_IMPOSSIBLE);
    ret = backward_run(&backward, &params, h, norm, &cm);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_NORMALISATION_FACTOR);

    /* The prune threshold is checked by each Viterbi run */
    for (j = 0; j < sizeof(bad_thresholds) / sizeof(*bad_thresholds); j++) {
        bad_params = params;
        bad_params.prune_threshold = bad_thresholds[j];
        ret = viterbi_run(&viterbi, &bad_params, 0, 4, h, match, &path_length, left,
            right, parent, left_min, left_max, NULL);
        CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_PRUNING);
    }
    tsls_compressed_matrix_free(&cm);

    ret = tsls_compressed_matrix_alloc(&cm, 3, 1024);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = forward_run(&forward, &params, h, &cm);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_SITE_RANGE);
    tsls_compressed_matrix_free(&cm);

    tsls_viterbi_free(&viterbi);
    tsls_forward_free(&forward);
    tsls_backward_free(&backward);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

/* Run Viterbi and the forward algorithm with the specified parameters, and
 * check the results against those of new ones. */
static void
verify_params(tsls_viterbi_t *viterbi, tsls_forward_t *forward,
    const tsls_index_t *index, const params_t *params, const tsls_allele_t *h)
{
    int ret;
    tsls_viterbi_t fresh;
    tsls_forward_t fresh_forward;
    tsls_compressed_matrix_t fm[2];
    tsls_viterbi_t *viterbis[] = { viterbi, &fresh };
    tsls_forward_t *forwards[] = { forward, &fresh_forward };
    tsls_allele_t match[2][4];
    double left[2][4], right[2][4], left_min[2][4], left_max[2][4];
    tsk_id_t parent[2][4];
    size_t path_length[2];
    size_t j, k;

    ret = tsls_viterbi_alloc(&fresh, index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_forward_alloc(
        &fresh_forward, index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    for (j = 0; j < 2; j++) {
        ret = viterbi_run(viterbis[j], params, 0, 4, h, match[j], &path_length[j],
            left[j], right[j], parent[j], left_min[j], left_max[j], NULL);
        CU_ASSERT_EQUAL_FATAL(ret, 0);
        ret = tsls_compressed_matrix_alloc(&fm[j], 4, 1024);
        CU_ASSERT_EQUAL_FATAL(ret, 0);
        ret = forward_run(forwards[j], params, h, &fm[j]);
        CU_ASSERT_EQUAL_FATAL(ret, 0);
    }
    if (params->prune_threshold == 0 && !params->sample_ties) {
        /* These are the options of a run that is given none */
        ret = tsls_viterbi_run(&fresh, h, params->recombination_probability,
            params->mismatch_probability, NULL, 0, 4, match[1], &path_length[1], left[1],
            right[1], parent[1], left_min[1], left_max[1], NULL);
        CU_ASSERT_EQUAL_FATAL(ret, 0);
    }
    CU_ASSERT_EQUAL_FATAL(path_length[0], path_length[1]);
    for (k = 0; k < path_length[0]; k++) {
        CU_ASSERT_EQUAL(left[0][k], left[1][k]);
        CU_ASSERT_EQUAL(right[0][k], right[1][k]);
        CU_ASSERT_EQUAL(parent[0][k], parent[1][k]);
    }
    for (k = 0; k < 4; k++) {
        CU_ASSERT_EQUAL(match[0][k], match[1][k]);
        CU_ASSERT_EQUAL(fm[0].normalisation_factor[k], fm[1].normalisation_factor[k]);
        CU_ASSERT_EQUAL(fm[0].num_values[k], fm[1].num_values[k]);
    }
    CU_ASSERT_EQUAL(tsls_viterbi_get_mean_traceback_size(viterbi),
        tsls_viterbi_get_mean_traceback_size(&fresh));
    for (j = 0; j < 2; j++) {
        tsls_compressed_matrix_free(&fm[j]);
    }
    tsls_viterbi_free(&fresh);
    tsls_forward_free(&fresh_forward);
}

static void
test_params_change(void)
{
    int ret;
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_viterbi_t viterbi;
    tsls_forward_t forward;
    /* The haplotype of node 1 with a mismatch at the last site */
    tsls_allele_t h[] = { 1, 1, 2, 3 };
    double high_rho[] = { 0.5, 0.5, 0.5, 0.5 };
    double low_mu[] = { 1e-6, 1e-6, 1e-3, 1e-6 };
    params_t params[] = {
        { rho, mu, 0, 0, false },
        { high_rho, low_mu, 0, 0, false },
        { rho, low_mu, 0.5, 0, false },
        { high_rho, mu, 0.01, 0, false },
        { rho, mu, 0, 0, false },
    };
    size_t j;

    build_forest_ts(&ts, false);
    ret = index_init_acgt(&index, &ts);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_viterbi_alloc(
        &viterbi, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_forward_alloc(
        &forward, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);

    /* The results depend only on the parameters of the run, and not on those
     * of the runs before it */
    for (j = 0; j < sizeof(params) / sizeof(*params); j++) {
        verify_params(&viterbi, &forward, &index, &params[j], h);
    }

    tsls_viterbi_free(&viterbi);
    tsls_forward_free(&forward);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

/*===================================================================
 * Building tree sequences
 *===================================================================
 */

static void *
test_malloc(size_t size)
{
    void *p = malloc(size > 0 ? size : 1);

    CU_ASSERT_FATAL(p != NULL);
    return p;
}

/* Sort the tables and build the tree sequence, freeing the tables. */
static void
finalise_tables(tsk_table_collection_t *tables, tsk_treeseq_t *ts)
{
    int ret;

    ret = tsk_table_collection_sort(tables, NULL, 0);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsk_treeseq_init(
        ts, tables, TSK_TS_INIT_BUILD_INDEXES | TSK_TS_INIT_COMPUTE_MUTATION_PARENTS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    tsk_table_collection_free(tables);
}

typedef struct {
    double left;
    double right;
    tsk_id_t parent;
    tsk_id_t child;
} edge_spec_t;

typedef struct {
    tsk_id_t site;
    tsk_id_t node;
    const char *derived_state;
} mutation_spec_t;

/* Build a tree sequence from the specified rows. The sites are at the
 * specified positions, which must be increasing, with ancestral state A.
 * tskit sorts the mutations at a site by the times of their nodes (oldest
 * first), keeping the order given for mutations on the same node. */
static void
build_ts(tsk_treeseq_t *ts, double sequence_length, tsk_size_t num_nodes,
    const double *time, tsk_size_t num_edges, const edge_spec_t *edges,
    tsk_size_t num_sites, const double *position, tsk_size_t num_mutations,
    const mutation_spec_t *mutations)
{
    int ret;
    tsk_size_t j;
    tsk_table_collection_t tables;

    ret = tsk_table_collection_init(&tables, 0);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    tables.sequence_length = sequence_length;
    for (j = 0; j < num_nodes; j++) {
        tsk_node_table_add_row(&tables.nodes, time[j] == 0 ? TSK_NODE_IS_SAMPLE : 0,
            time[j], TSK_NULL, TSK_NULL, NULL, 0);
    }
    for (j = 0; j < num_edges; j++) {
        tsk_edge_table_add_row(&tables.edges, edges[j].left, edges[j].right,
            edges[j].parent, edges[j].child, NULL, 0);
    }
    for (j = 0; j < num_sites; j++) {
        tsk_site_table_add_row(&tables.sites, position[j], "A", 1, NULL, 0);
    }
    for (j = 0; j < num_mutations; j++) {
        tsk_mutation_table_add_row(&tables.mutations, mutations[j].site,
            mutations[j].node, TSK_NULL, TSK_UNKNOWN_TIME, mutations[j].derived_state,
            (tsk_size_t) strlen(mutations[j].derived_state), NULL, 0);
    }
    finalise_tables(&tables, ts);
}

/* A linear congruential generator, so that the random examples are the same
 * everywhere. */
static uint64_t
rng_next(uint64_t *state)
{
    *state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
    return *state >> 33;
}

static tsk_size_t
rng_below(uint64_t *state, tsk_size_t n)
{
    return (tsk_size_t) (rng_next(state) % n);
}

static double
rng_uniform(uint64_t *state)
{
    return (double) rng_next(state) / 2147483648.0;
}

#define WF_POPULATION_SIZE 12
#define WF_GENERATIONS     20
#define WF_NUM_SITES       48

/* A random tree sequence from a haploid Wright-Fisher simulation, which is
 * not simplified: the trees are deep, with polytomies, unary nodes and
 * several roots, and share subtrees. Each child recombines with probability
 * num_trees_hint / (population size * generations); one in two of these
 * inherits only one side of its breakpoint, so that nodes enter and leave
 * the trees at all depths. Sites have up to three mutations, on any nodes
 * (and so on the same node, on nodes that are not in the tree, and back to
 * the state inherited). */
static void
build_wf_ts(tsk_treeseq_t *ts, uint64_t seed, double num_trees_hint)
{
    int ret;
    const tsk_size_t L = 100;
    const double recombination = num_trees_hint / (WF_POPULATION_SIZE * WF_GENERATIONS);
    const tsk_size_t mutations_per_site[] = { 0, 1, 1, 1, 2, 3 };
    uint64_t rng = seed;
    tsk_id_t parents[WF_POPULATION_SIZE], children[WF_POPULATION_SIZE];
    tsk_id_t p1, p2, site;
    tsk_size_t j, k, x, sides, num_mutations, num_nodes;
    int g;
    tsk_table_collection_t tables;

    ret = tsk_table_collection_init(&tables, 0);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    tables.sequence_length = (double) L;
    for (j = 0; j < WF_POPULATION_SIZE; j++) {
        parents[j] = tsk_node_table_add_row(
            &tables.nodes, 0, WF_GENERATIONS, TSK_NULL, TSK_NULL, NULL, 0);
    }
    for (g = WF_GENERATIONS - 1; g >= 0; g--) {
        for (j = 0; j < WF_POPULATION_SIZE; j++) {
            children[j] = tsk_node_table_add_row(&tables.nodes,
                g == 0 ? TSK_NODE_IS_SAMPLE : 0, g, TSK_NULL, TSK_NULL, NULL, 0);
            p1 = parents[rng_below(&rng, WF_POPULATION_SIZE)];
            p2 = parents[rng_below(&rng, WF_POPULATION_SIZE)];
            if (rng_uniform(&rng) < recombination) {
                x = 1 + rng_below(&rng, L - 1);
                /* 0: the left side only; 1: the right side only */
                sides = rng_below(&rng, 4);
                if (sides != 1) {
                    tsk_edge_table_add_row(
                        &tables.edges, 0, (double) x, p1, children[j], NULL, 0);
                }
                if (sides != 0) {
                    tsk_edge_table_add_row(
                        &tables.edges, (double) x, (double) L, p2, children[j], NULL, 0);
                }
            } else {
                tsk_edge_table_add_row(
                    &tables.edges, 0, (double) L, p1, children[j], NULL, 0);
            }
        }
        memcpy(parents, children, sizeof(parents));
    }
    num_nodes = tables.nodes.num_rows;
    for (j = 0; j < WF_NUM_SITES; j++) {
        /* A position in the site's own interval of length 2, in tenths, so
         * that some sites are on breakpoints */
        site = tsk_site_table_add_row(&tables.sites,
            (double) (20 * j + 1 + rng_below(&rng, 19)) / 10, acgt[rng_below(&rng, 4)],
            1, NULL, 0);
        num_mutations = mutations_per_site[rng_below(&rng, 6)];
        for (k = 0; k < num_mutations; k++) {
            tsk_mutation_table_add_row(&tables.mutations, site,
                (tsk_id_t) rng_below(&rng, num_nodes), TSK_NULL, TSK_UNKNOWN_TIME,
                acgt[rng_below(&rng, 4)], 1, NULL, 0);
        }
    }
    finalise_tables(&tables, ts);
}

/*===================================================================
 * Matrix-based reference
 *===================================================================
 */

/* A matrix-based implementation of the Li and Stephens HMM, with a value
 * for every node of a tree sequence at every site, as a reference (see
 * tests/reference.py). The states at a site are the nodes in the tree there
 * (those with a parent or a child). A node can only be copied from one site
 * to the next without recombination if it is in every tree from the tree of
 * the previous site to the tree of this one. The trees are found from the
 * edge table, and the states are encoded as ACGT. Arrays are indexed by
 * site * num_nodes + node. */
typedef struct {
    /* The likelihood model (TSLS_MODEL_ALL_NODES etc.) */
    int model;
    tsk_size_t num_sites;
    tsk_size_t num_nodes;
    double sequence_length;
    const double *position;
    tsk_id_t *parent;
    tsls_allele_t *allele;
    bool *present;
    bool *continuous;
    /* The number of nodes in the tree at each site */
    tsk_size_t *num_tree_nodes;
} reference_t;

#define REFERENCE_NUM_ALLELES 4

/* Find the parent of each node in the tree at position x, and whether each
 * node is in the tree. */
static void
tree_at(const tsk_treeseq_t *ts, double x, tsk_id_t *parent, bool *in_tree)
{
    const tsk_edge_table_t *edges = &ts->tables->edges;
    const tsk_size_t N = tsk_treeseq_get_num_nodes(ts);
    tsk_size_t j;

    for (j = 0; j < N; j++) {
        parent[j] = TSK_NULL;
        in_tree[j] = false;
    }
    for (j = 0; j < edges->num_rows; j++) {
        if (edges->left[j] <= x && x < edges->right[j]) {
            parent[edges->child[j]] = edges->parent[j];
            in_tree[edges->child[j]] = true;
            in_tree[edges->parent[j]] = true;
        }
    }
}

static void
reference_init(reference_t *self, const tsk_treeseq_t *ts, int model)
{
    const tsk_size_t N = tsk_treeseq_get_num_nodes(ts);
    const tsk_size_t m = tsk_treeseq_get_num_sites(ts);
    const tsk_size_t num_trees = tsk_treeseq_get_num_trees(ts);
    const double *breakpoints = tsk_treeseq_get_breakpoints(ts);
    const tsk_site_table_t *sites = &ts->tables->sites;
    bool *tree_present = test_malloc(num_trees * N * sizeof(bool));
    tsk_size_t *site_tree = test_malloc(m * sizeof(tsk_size_t));
    tsk_id_t *tmp_parent = test_malloc(N * sizeof(tsk_id_t));
    tsls_allele_t *state = test_malloc(N * sizeof(tsls_allele_t));
    tsk_id_t *parent;
    tsk_size_t j, k, t, u;
    tsk_id_t v;
    tsls_allele_t ancestral;

    self->model = model;
    self->num_sites = m;
    self->num_nodes = N;
    self->sequence_length = tsk_treeseq_get_sequence_length(ts);
    self->num_tree_nodes = test_malloc((m + 1) * sizeof(tsk_size_t));
    self->position = sites->position;
    self->parent = test_malloc(m * N * sizeof(tsk_id_t));
    self->allele = test_malloc(m * N * sizeof(tsls_allele_t));
    self->present = test_malloc(m * N * sizeof(bool));
    self->continuous = test_malloc(m * N * sizeof(bool));

    for (t = 0; t < num_trees; t++) {
        tree_at(ts, breakpoints[t], tmp_parent, tree_present + t * N);
    }
    t = 0;
    for (j = 0; j < m; j++) {
        while (breakpoints[t + 1] <= sites->position[j]) {
            t++;
        }
        site_tree[j] = t;
        parent = self->parent + j * N;
        tree_at(ts, sites->position[j], parent, self->present + j * N);
        self->num_tree_nodes[j] = 0;
        for (u = 0; u < N; u++) {
            state[u] = -1;
            self->num_tree_nodes[j] += self->present[j * N + u];
        }
        /* Later mutations on a node replace earlier ones */
        for (k = 0; k < ts->site_mutations_length[j]; k++) {
            state[ts->site_mutations[j][k].node]
                = acgt_code(ts->site_mutations[j][k].derived_state[0]);
        }
        ancestral = acgt_code(sites->ancestral_state[sites->ancestral_state_offset[j]]);
        for (u = 0; u < N; u++) {
            v = (tsk_id_t) u;
            while (v != TSK_NULL && state[v] == -1) {
                v = parent[v];
            }
            self->allele[j * N + u] = v == TSK_NULL ? ancestral : state[v];
            self->continuous[j * N + u] = self->present[j * N + u];
            for (k = j == 0 ? t : site_tree[j - 1]; k <= t; k++) {
                self->continuous[j * N + u] &= tree_present[k * N + u];
            }
        }
    }
    free(tree_present);
    free(site_tree);
    free(tmp_parent);
    free(state);
}

static void
reference_free(reference_t *self)
{
    free(self->parent);
    free(self->allele);
    free(self->present);
    free(self->continuous);
    free(self->num_tree_nodes);
}

/* Returns the number of nodes that a recombination chooses among at site j
 * in the reference's model: every node, or the nodes in the tree at the
 * site. A site with no nodes in the tree has no states, so the number is
 * not used there, and is 1 so that nothing is divided by zero. */
static double
reference_num_nodes(const reference_t *self, tsk_size_t j)
{
    if (self->model == TSLS_MODEL_ALL_NODES) {
        return (double) self->num_nodes;
    }
    return (double) TSK_MAX(self->num_tree_nodes[j], 1);
}

/* Returns whether a node that is not in every tree between two sites must
 * recombine in the reference's model, with all of its probability. */
static bool
reference_forced(const reference_t *self)
{
    return self->model == TSLS_MODEL_CONSERVING;
}

static double
reference_emission(tsls_allele_t node_state, tsls_allele_t state, double mu)
{
    if (state == TSLS_MISSING_DATA || node_state == state) {
        return 1 - (REFERENCE_NUM_ALLELES - 1) * mu;
    }
    return mu;
}

/* Returns the weight that a path over the sites from start begins with on
 * a node in the tree at start, before the emission there: the value that
 * the forward algorithm gives each of those nodes. The start is uniform
 * over n nodes, of which those in the tree keep the part that does not
 * recombine, and the recombining part of all of them is shared out among n
 * nodes again. */
static double
reference_start_weight(const reference_t *self, const params_t *params, tsk_id_t start)
{
    const tsk_size_t N = self->num_nodes;
    const double n = reference_num_nodes(self, (tsk_size_t) start);
    const double rho = params->recombination_probability[start];
    double num_present = 0;
    tsk_size_t u;

    for (u = 0; u < N; u++) {
        num_present += self->present[(tsk_size_t) start * N + u];
    }
    return (1 - rho + rho * num_present / n) / n;
}

/* Returns the log likelihood of the most likely path over sites
 * [start, end), where a path begins with the weight of
 * reference_start_weight, staying on a node has probability
 * 1 - rho + rho / n and switching to a given node rho / n. If V is not
 * NULL, the values at each site, normalised by the maximum, are stored in
 * it, and the maximum values in c. */
static double
reference_viterbi(const reference_t *self, const params_t *params, tsk_id_t start,
    tsk_id_t end, const tsls_allele_t *h, double *V, double *c)
{
    const tsk_size_t N = self->num_nodes;
    double *v = test_malloc(N * sizeof(double));
    const bool *present, *continuous;
    double log_likelihood = 0;
    double n, rho, x, max, switched;
    tsk_size_t u;
    tsk_id_t j;

    x = reference_start_weight(self, params, start);
    for (u = 0; u < N; u++) {
        v[u] = self->present[(tsk_size_t) start * N + u] * x;
    }
    for (j = start; j < end; j++) {
        n = reference_num_nodes(self, (tsk_size_t) j);
        rho = params->recombination_probability[j];
        present = self->present + (tsk_size_t) j * N;
        continuous = j == start ? present : self->continuous + (tsk_size_t) j * N;
        /* The best value of a switch into the site: from the best node of
         * the last site, whose value is 1, or by the forced switch of a
         * node that is not in every tree since */
        switched = rho / n;
        if (reference_forced(self)) {
            for (u = 0; u < N; u++) {
                if (!continuous[u]) {
                    switched = TSK_MAX(switched, v[u] / n);
                }
            }
        }
        max = 0;
        for (u = 0; u < N; u++) {
            x = v[u];
            if (j > start) {
                x = continuous[u] ? x : 0;
                x = TSK_MAX(x * (1 - rho + rho / n), switched);
            }
            x *= reference_emission(self->allele[(tsk_size_t) j * N + u], h[j],
                params->mismatch_probability[j]);
            v[u] = present[u] ? x : 0;
            max = TSK_MAX(max, v[u]);
        }
        for (u = 0; u < N; u++) {
            v[u] /= max;
            if (V != NULL) {
                V[(tsk_size_t) j * N + u] = v[u];
            }
        }
        if (c != NULL) {
            c[j] = max;
        }
        log_likelihood += log(max);
    }
    free(v);
    return log_likelihood;
}

/* Returns the log likelihood of the specified path (the node copied at each
 * site of [start, end)) under the model of reference_viterbi. Copying the same
 * node at consecutive sites is a switch if the node is not in the tree over
 * the whole interval between them. */
static double
reference_path_log_likelihood(const reference_t *self, const params_t *params,
    tsk_id_t start, tsk_id_t end, const tsls_allele_t *h, const tsk_id_t *path)
{
    const tsk_size_t N = self->num_nodes;
    double log_likelihood = 0;
    double n, rho, p_t;
    tsk_size_t k;
    tsk_id_t j;

    for (j = start; j < end; j++) {
        k = (tsk_size_t) j * N + (tsk_size_t) path[j];
        n = reference_num_nodes(self, (tsk_size_t) j);
        rho = params->recombination_probability[j];
        CU_ASSERT_FATAL(self->present[k]);
        if (j == start) {
            p_t = reference_start_weight(self, params, start);
        } else if (path[j - 1] == path[j] && self->continuous[k]) {
            p_t = 1 - rho + rho / n;
        } else if (reference_forced(self)
                   && !self->continuous[(tsk_size_t) j * N + (tsk_size_t) path[j - 1]]) {
            p_t = 1 / n;
        } else {
            p_t = rho / n;
        }
        log_likelihood += log(p_t
                              * reference_emission(self->allele[k], h[j],
                                  params->mismatch_probability[j]));
    }
    return log_likelihood;
}

/* Returns the log likelihood of the specified path with a breakpoint moved
 * to site j, or minus infinity if that is not a path with the same
 * switches. The path copies a node v over the sites [first, site) and a
 * node u over [site, last), for some site, and so then v over [first, j)
 * and u over [j, last). Each must be in the tree over the whole interval
 * between the sites it is copied at, as the path has another switch
 * otherwise. v and u can be the same node: the path still switches at j. */
static double
reference_moved_log_likelihood(const reference_t *self, const params_t *params,
    tsk_id_t start, tsk_id_t end, const tsls_allele_t *h, const tsk_id_t *path,
    tsk_id_t first, tsk_id_t j, tsk_id_t last)
{
    const tsk_size_t N = self->num_nodes;
    const double n = reference_num_nodes(self, (tsk_size_t) j);
    const double rho = params->recombination_probability[j];
    const tsk_id_t v = path[first];
    const tsk_id_t u = path[last - 1];
    tsk_id_t *moved = test_malloc(self->num_sites * sizeof(tsk_id_t));
    double log_likelihood = -INFINITY;
    bool valid = true;
    tsk_size_t index;
    tsk_id_t k;

    memcpy(moved, path, self->num_sites * sizeof(tsk_id_t));
    for (k = first; k < last; k++) {
        moved[k] = k < j ? v : u;
        index = (tsk_size_t) k * N + (tsk_size_t) moved[k];
        valid = valid && self->present[index]
                && (k == first || k == j || self->continuous[index]);
    }
    if (valid) {
        log_likelihood
            = reference_path_log_likelihood(self, params, start, end, h, moved);
        if (u == v && self->continuous[(tsk_size_t) j * N + (tsk_size_t) u]) {
            /* The switch at j was counted as staying */
            log_likelihood += log(rho / n) - log(1 - rho + rho / n);
        }
    }
    free(moved);
    return log_likelihood;
}

/* Find the first and last sites that the breakpoint at site of the
 * specified path can move to without changing the likelihood of the path,
 * by moving it a site at a time for as long as the likelihood stays the
 * same. The path copies one node over the sites [first, site) and another
 * over [site, last), and both keep at least one site. */
static void
reference_breakpoint_range(const reference_t *self, const params_t *params,
    tsk_id_t start, tsk_id_t end, const tsls_allele_t *h, const tsk_id_t *path,
    tsk_id_t first, tsk_id_t site, tsk_id_t last, tsk_id_t *range_first,
    tsk_id_t *range_last)
{
    const double value = reference_moved_log_likelihood(
        self, params, start, end, h, path, first, site, last);
    tsk_id_t j;

    CU_ASSERT_FATAL(value > -INFINITY);
    j = site;
    while (j - 1 > first
           && fabs(reference_moved_log_likelihood(
                       self, params, start, end, h, path, first, j - 1, last)
                   - value)
                  < 1e-9) {
        j--;
    }
    *range_first = j;
    j = site;
    while (j + 1 < last
           && fabs(reference_moved_log_likelihood(
                       self, params, start, end, h, path, first, j + 1, last)
                   - value)
                  < 1e-9) {
        j++;
    }
    *range_last = j;
}

/* Compute the normalised forward probabilities F and the normalisation
 * factors c. We start from the uniform distribution over the n nodes, of
 * which the nodes not in the tree at the first site are lost. Recombination
 * redistributes the total over the states at the previous site, including
 * the nodes that are no longer in the tree. */
static void
reference_forward(const reference_t *self, const params_t *params,
    const tsls_allele_t *h, double *F, double *c)
{
    const tsk_size_t N = self->num_nodes;
    const tsk_size_t m = self->num_sites;
    double *f = test_malloc(N * sizeof(double));
    double n, rho, total, left, recombining, sum;
    tsk_size_t j, u, k;

    n = reference_num_nodes(self, 0);
    for (u = 0; u < N; u++) {
        f[u] = self->present[u] / n;
    }
    for (j = 0; j < m; j++) {
        n = reference_num_nodes(self, j);
        rho = params->recombination_probability[j];
        total = 0;
        left = 0;
        for (u = 0; u < N; u++) {
            total += f[u];
            if (!self->continuous[j * N + u]) {
                left += f[u];
            }
        }
        recombining = rho / n * total;
        if (reference_forced(self)) {
            recombining += (1 - rho) * left / n;
        }
        sum = 0;
        for (u = 0; u < N; u++) {
            k = j * N + u;
            f[u] = self->continuous[k] ? f[u] : 0;
            f[u] = (f[u] * (1 - rho) + recombining)
                   * reference_emission(
                       self->allele[k], h[j], params->mismatch_probability[j]);
            f[u] = self->present[k] ? f[u] : 0;
            sum += f[u];
        }
        c[j] = sum;
        for (u = 0; u < N; u++) {
            k = j * N + u;
            f[u] = self->present[k] ? TSK_MAX(f[u] / sum, DBL_MIN) : 0;
            F[k] = f[u];
        }
    }
    free(f);
}

/* Compute the backward probabilities B, scaled by the forward
 * normalisation factors c. */
static void
reference_backward(const reference_t *self, const params_t *params,
    const tsls_allele_t *h, const double *c, double *B)
{
    const tsk_size_t N = self->num_nodes;
    const tsk_size_t m = self->num_sites;
    double *b = test_malloc(N * sizeof(double));
    double n, rho;
    double total = 0;
    tsk_size_t j, u, k;

    for (u = 0; u < N; u++) {
        b[u] = self->present[(m - 1) * N + u];
    }
    for (j = m; j-- > 0;) {
        if (j < m - 1) {
            rho = params->recombination_probability[j + 1];
            n = reference_num_nodes(self, j + 1);
            for (u = 0; u < N; u++) {
                if (!self->continuous[(j + 1) * N + u]) {
                    /* (1 - rho) x + rho total / n is total / n when x is */
                    b[u] = reference_forced(self) ? total / n : 0;
                }
                b[u] = ((1 - rho) * b[u] + rho * total / n) / c[j + 1];
                b[u] = self->present[j * N + u] ? TSK_MAX(b[u], DBL_MIN) : 0;
            }
        }
        total = 0;
        for (u = 0; u < N; u++) {
            k = j * N + u;
            B[k] = b[u];
            if (self->present[k]) {
                b[u] *= reference_emission(
                    self->allele[k], h[j], params->mismatch_probability[j]);
            } else {
                b[u] = 0;
            }
            total += b[u];
        }
    }
    free(b);
}

/*===================================================================
 * Checking against the matrix-based reference
 *===================================================================
 */

static bool
is_close(double a, double b)
{
    return fabs(a - b) <= 1e-9 * TSK_MAX(fabs(a), fabs(b)) + 1e-300;
}

/* A tree sequence with its index and reference, and one of each of the
 * algorithms: for Viterbi, one that processes sites in each of the ways
 * there are: with the default settings (numbering the trees that span many
 * sites), with every tree numbered so that sites are sparse wherever they
 * can be, and with every site dense. */
enum { VITERBI_DEFAULT, VITERBI_SPARSE, VITERBI_DENSE, NUM_VITERBI };

typedef struct {
    /* The likelihood model of the reference and the algorithms */
    int model;
    tsk_treeseq_t ts;
    tsls_index_t index;
    reference_t reference;
    tsls_viterbi_t viterbi[NUM_VITERBI];
    tsls_forward_t forward;
    tsls_backward_t backward;
    tsls_path_sampler_t path_sampler;
    tsls_allele_probabilities_t allele_probabilities;
    tsk_size_t num_sites;
    tsk_size_t num_nodes;
    /* The total number of sites processed sparsely by each Viterbi */
    size_t num_sparse_sites[NUM_VITERBI];
} fixture_t;

/* Check the index's number of nodes in the tree at each site against the
 * reference's. */
static void
fixture_check_num_tree_nodes(const fixture_t *self)
{
    const bool *present;
    tsk_size_t j, u, count;

    for (j = 0; j < self->num_sites; j++) {
        present = self->reference.present + j * self->num_nodes;
        count = 0;
        for (u = 0; u < self->num_nodes; u++) {
            count += present[u];
        }
        CU_ASSERT_EQUAL(self->index.num_tree_nodes[j], count);
    }
}

/* The likelihood model of the fixtures, which a test that runs other tests
 * under each model changes (see run_with_model). */
static int fixture_model = TSLS_MODEL_ALL_NODES;

/* Returns the number of repetitions of a test's examples: all of them in
 * the default model, and the specified smaller number when the test is run
 * again under another model, where the examples that differ only in their
 * random numbers add little. */
static size_t
fixture_repetitions(size_t num_default, size_t num_other)
{
    return fixture_model == TSLS_MODEL_ALL_NODES ? num_default : num_other;
}

/* Set up the fixture for the tree sequence built in self->ts, with the
 * current model of the fixtures. */
static void
fixture_init(fixture_t *self)
{
    int ret, j;

    self->model = fixture_model;
    self->num_sites = tsk_treeseq_get_num_sites(&self->ts);
    self->num_nodes = tsk_treeseq_get_num_nodes(&self->ts);
    ret = index_init_acgt(&self->index, &self->ts);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    reference_init(&self->reference, &self->ts, self->model);
    for (j = 0; j < NUM_VITERBI; j++) {
        ret = tsls_viterbi_alloc(
            &self->viterbi[j], &self->index, self->model, TSLS_EXTENDED_CHECKS);
        CU_ASSERT_EQUAL_FATAL(ret, 0);
        self->num_sparse_sites[j] = 0;
    }
    ret = tsls_viterbi_set_sparse_min_sites(&self->viterbi[VITERBI_SPARSE], 1);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    /* No tree has this many sites, so every site is dense */
    ret = tsls_viterbi_set_sparse_min_sites(&self->viterbi[VITERBI_DENSE], INT_MAX);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_forward_alloc(
        &self->forward, &self->index, self->model, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_backward_alloc(
        &self->backward, &self->index, self->model, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_path_sampler_alloc(
        &self->path_sampler, &self->index, self->model, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_allele_probabilities_alloc(
        &self->allele_probabilities, &self->index, self->model);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    fixture_check_num_tree_nodes(self);
}

static void
fixture_free(fixture_t *self)
{
    int j;

    for (j = 0; j < NUM_VITERBI; j++) {
        tsls_viterbi_free(&self->viterbi[j]);
    }
    tsls_forward_free(&self->forward);
    tsls_backward_free(&self->backward);
    tsls_path_sampler_free(&self->path_sampler);
    tsls_allele_probabilities_free(&self->allele_probabilities);
    reference_free(&self->reference);
    tsls_index_free(&self->index);
    tsk_treeseq_free(&self->ts);
}

/* A matrix with blocks that are large enough for the values of any site, as
 * the Python module allocates them. */
static void
fixture_matrix_alloc(const fixture_t *self, tsls_compressed_matrix_t *matrix)
{
    int ret = tsls_compressed_matrix_alloc(
        matrix, self->num_sites, 2 * (self->num_nodes + 1) * sizeof(double));

    CU_ASSERT_EQUAL_FATAL(ret, 0);
}

/* Decode the values of every node at a site: the value of a node in the
 * tree is that of its nearest ancestor (or itself) in the site's list, and
 * the other nodes have the value 0. */
static void
decode_site(const fixture_t *self, const tsls_compressed_matrix_t *matrix,
    tsk_size_t site, double *values)
{
    const tsk_size_t N = self->num_nodes;
    const tsk_id_t *parent = self->reference.parent + site * N;
    const bool *present = self->reference.present + site * N;
    double *listed = test_malloc(N * sizeof(double));
    tsk_size_t num_bad = 0;
    tsk_size_t k, u;
    tsk_id_t v;

    for (u = 0; u < N; u++) {
        listed[u] = -1;
    }
    for (k = 0; k < matrix->num_values[site]; k++) {
        v = matrix->nodes[site][k];
        /* The nodes listed are in the tree, each once, with a value */
        if (0 <= v && v < (tsk_id_t) N && present[v] && listed[v] == -1
            && matrix->values[site][k] >= 0) {
            listed[v] = matrix->values[site][k];
        } else {
            num_bad++;
        }
    }
    for (u = 0; u < N; u++) {
        values[u] = 0;
        if (present[u]) {
            v = (tsk_id_t) u;
            while (v != TSK_NULL && listed[v] < 0) {
                v = parent[v];
            }
            if (v == TSK_NULL) {
                /* Every root is listed */
                num_bad++;
            } else {
                values[u] = listed[v];
            }
        }
    }
    CU_ASSERT_EQUAL_FATAL(num_bad, 0);
    free(listed);
}

/* Run Viterbi over the sites [start, end) and check the path: its segments
 * tile the window, its nodes are in the tree at each site, the matched
 * haplotype is the alleles of its nodes, and the range of positions that
 * each breakpoint can have is that of the reference. If matrix is not NULL,
 * the values are stored in it. Returns the log likelihood of the path under
 * the reference model. */
static double
check_viterbi_path(const fixture_t *self, tsls_viterbi_t *viterbi,
    const params_t *params, tsk_id_t start, tsk_id_t end, const tsls_allele_t *h,
    tsls_compressed_matrix_t *matrix)
{
    int ret;
    const tsk_size_t N = self->num_nodes;
    const tsk_size_t m = self->num_sites;
    const reference_t *reference = &self->reference;
    tsls_allele_t *match = test_malloc(m * sizeof(tsls_allele_t));
    double *left = test_malloc(m * sizeof(double));
    double *right = test_malloc(m * sizeof(double));
    tsk_id_t *parent = test_malloc(m * sizeof(tsk_id_t));
    double *left_min = test_malloc(m * sizeof(double));
    double *left_max = test_malloc(m * sizeof(double));
    tsk_id_t *path = test_malloc(m * sizeof(tsk_id_t));
    /* The first site of each segment, and the end of the window */
    tsk_id_t *first = test_malloc((m + 1) * sizeof(tsk_id_t));
    size_t path_length, k;
    double log_likelihood;
    tsk_id_t j, range_first, range_last;

    ret = viterbi_run(viterbi, params, start, end, h, match, &path_length, left, right,
        parent, left_min, left_max, matrix);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_FATAL(path_length >= 1 && path_length <= (size_t) (end - start));
    /* The segments are listed from right to left */
    CU_ASSERT_EQUAL(right[0],
        end == (tsk_id_t) m ? reference->sequence_length : reference->position[end]);
    CU_ASSERT_EQUAL(left[path_length - 1], start == 0 ? 0 : reference->position[start]);
    for (k = 0; k < path_length; k++) {
        CU_ASSERT(left[k] < right[k]);
        if (k > 0) {
            CU_ASSERT_EQUAL(right[k], left[k - 1]);
        }
    }
    k = path_length - 1;
    first[k] = start;
    for (j = start; j < end; j++) {
        while (reference->position[j] >= right[k]) {
            CU_ASSERT_FATAL(k > 0);
            k--;
            first[k] = j;
        }
        path[j] = parent[k];
        CU_ASSERT_FATAL(0 <= path[j] && path[j] < (tsk_id_t) N);
        CU_ASSERT_EQUAL(
            match[j], reference->allele[(tsk_size_t) j * N + (tsk_size_t) path[j]]);
    }
    log_likelihood
        = reference_path_log_likelihood(reference, params, start, end, h, path);
    CU_ASSERT_EQUAL(left_min[path_length - 1], left[path_length - 1]);
    CU_ASSERT_EQUAL(left_max[path_length - 1], left[path_length - 1]);
    for (k = 0; k + 1 < path_length; k++) {
        reference_breakpoint_range(reference, params, start, end, h, path, first[k + 1],
            first[k], k == 0 ? end : first[k - 1], &range_first, &range_last);
        CU_ASSERT_EQUAL(left_min[k], reference->position[range_first]);
        CU_ASSERT_EQUAL(left_max[k], reference->position[range_last]);
    }
    free(match);
    free(left);
    free(right);
    free(parent);
    free(left_min);
    free(left_max);
    free(path);
    free(first);
    return log_likelihood;
}

/* Check the values stored by Viterbi for the sites [start, end) against
 * the reference implementation. */
static void
check_viterbi_matrix(fixture_t *self, const params_t *params, tsk_id_t start,
    tsk_id_t end, const tsls_allele_t *h, const tsls_compressed_matrix_t *matrix)
{
    const tsk_size_t N = self->num_nodes;
    const tsk_size_t m = self->num_sites;
    double *V = test_malloc(m * N * sizeof(double));
    double *c = test_malloc(m * sizeof(double));
    double *values = test_malloc(N * sizeof(double));
    tsk_size_t num_different = 0;
    tsk_size_t j, k, u;

    reference_viterbi(&self->reference, params, start, end, h, V, c);
    for (j = 0; j < m; j++) {
        if (j < (tsk_size_t) start || j >= (tsk_size_t) end) {
            /* Nothing is stored outside the window */
            CU_ASSERT_EQUAL(matrix->num_values[j], 0);
            continue;
        }
        CU_ASSERT(is_close(matrix->normalisation_factor[j], c[j]));
        CU_ASSERT_FATAL(matrix->flags[j] != NULL);
        for (k = 0; k < matrix->num_values[j]; k++) {
            CU_ASSERT(matrix->flags[j][k] == 0 || matrix->flags[j][k] == 1);
        }
        decode_site(self, matrix, j, values);
        for (u = 0; u < N; u++) {
            num_different += !is_close(values[u], V[j * N + u]);
        }
    }
    CU_ASSERT_EQUAL(num_different, 0);
    free(V);
    free(c);
    free(values);
}

/* How much to check of a Viterbi run: that the paths are valid; also that
 * they have the same likelihood, that of the best path (pruning can lose
 * it); and also that the values stored are those of the reference
 * implementation (pruning changes them). */
enum { CHECK_VALID, CHECK_OPTIMAL, CHECK_EXACT };

/* Run Viterbi over the sites [start, end) with each of the HMMs, and with
 * the values stored, and check the results at the specified level. */
static void
check_viterbi_window(fixture_t *self, const params_t *params, tsk_id_t start,
    tsk_id_t end, const tsls_allele_t *h, int level)
{
    params_t seeded = *params;
    tsls_compressed_matrix_t matrix;
    double optimum = 0;
    double value;
    int j;

    if (level >= CHECK_OPTIMAL) {
        optimum = reference_viterbi(&self->reference, params, start, end, h, NULL, NULL);
    }
    for (j = 0; j < NUM_VITERBI; j++) {
        value = check_viterbi_path(self, &self->viterbi[j], params, start, end, h, NULL);
        CU_ASSERT(level < CHECK_OPTIMAL || is_close(value, optimum));
        self->num_sparse_sites[j] += self->viterbi[j].num_sparse_sites;
    }
    seeded.seed = (uint64_t) end;
    seeded.sample_ties = true;
    for (j = 0; j < NUM_VITERBI; j++) {
        value
            = check_viterbi_path(self, &self->viterbi[j], &seeded, start, end, h, NULL);
        CU_ASSERT(level < CHECK_OPTIMAL || is_close(value, optimum));
    }
    CU_ASSERT_EQUAL(self->viterbi[VITERBI_DENSE].num_sparse_sites, 0);
    /* Storing the values processes every site densely */
    fixture_matrix_alloc(self, &matrix);
    value = check_viterbi_path(
        self, &self->viterbi[VITERBI_SPARSE], params, start, end, h, &matrix);
    CU_ASSERT(level < CHECK_OPTIMAL || is_close(value, optimum));
    CU_ASSERT_EQUAL(self->viterbi[VITERBI_SPARSE].num_sparse_sites, 0);
    if (level >= CHECK_EXACT) {
        check_viterbi_matrix(self, params, start, end, h, &matrix);
    }
    tsls_compressed_matrix_free(&matrix);
}

static void
check_viterbi(fixture_t *self, const params_t *params, const tsls_allele_t *h)
{
    check_viterbi_window(self, params, 0, (tsk_id_t) self->num_sites, h, CHECK_EXACT);
}

/* Check the probability of copying a node with each allele at each
 * site, and the normalisation factors, against the forward and backward values
 * F and B and the normalisation factors c of the reference. */
static void
check_allele_probabilities(fixture_t *self, const params_t *params,
    const tsls_allele_t *h, const double *F, const double *B, const double *c)
{
    int ret;
    const tsk_size_t N = self->num_nodes;
    const tsk_size_t m = self->num_sites;
    /* More columns than any site has alleles */
    const tsk_size_t A = REFERENCE_NUM_ALLELES + 1;
    double *Q = test_malloc(m * A * sizeof(double));
    double *norm = test_malloc(m * sizeof(double));
    double expected[REFERENCE_NUM_ALLELES + 1];
    tsk_size_t num_different = 0;
    double total;
    tsk_size_t j, u, a;

    ret = tsls_allele_probabilities_run(&self->allele_probabilities, h,
        params->recombination_probability, params->mismatch_probability, A, norm, Q);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    for (j = 0; j < m; j++) {
        CU_ASSERT(is_close(norm[j], c[j]));
        for (a = 0; a < A; a++) {
            expected[a] = 0;
        }
        for (u = 0; u < N; u++) {
            expected[self->reference.allele[j * N + u]] += F[j * N + u] * B[j * N + u];
        }
        total = 0;
        for (a = 0; a < A; a++) {
            num_different += fabs(Q[j * A + a] - expected[a]) > 1e-9;
            total += Q[j * A + a];
        }
        CU_ASSERT_EQUAL(Q[j * A + REFERENCE_NUM_ALLELES], 0);
        CU_ASSERT_DOUBLE_EQUAL(total, 1, 1e-9);
    }
    CU_ASSERT_EQUAL(num_different, 0);
    free(Q);
    free(norm);
}

/* Check the sampled nodes, alleles, segments and window likelihood. */
static void
check_sample_path(fixture_t *self, const params_t *params, const tsls_allele_t *h,
    const double *F, const double *c)
{
    const reference_t *ref = &self->reference;
    const tsk_size_t m = ref->num_sites, N = ref->num_nodes;
    double left[MAX_TEST_SITES], right[MAX_TEST_SITES], ll, expected = 0;
    tsk_id_t parent[MAX_TEST_SITES];
    tsls_allele_t match[MAX_TEST_SITES];
    size_t length, k;
    int ret;

    CU_ASSERT_FATAL(m > 0 && m <= MAX_TEST_SITES);
    ret = path_sampler_run(&self->path_sampler, params, 0, (tsk_id_t) m, h, match,
        &length, left, right, parent, &ll);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    tsls_log_likelihood_t score;
    double likelihood;
    ret = tsls_log_likelihood_alloc(
        &score, &self->index, self->model, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_log_likelihood_run(&score, h, params->recombination_probability,
        params->mismatch_probability, 0, (tsk_id_t) m, &likelihood);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_DOUBLE_EQUAL(ll, likelihood, 1e-9);
    tsls_log_likelihood_free(&score);
    CU_ASSERT_FATAL(length > 0 && length <= m);
    CU_ASSERT_EQUAL(left[length - 1], 0);
    CU_ASSERT_EQUAL(right[0], ref->sequence_length);
    k = length - 1;
    for (tsk_size_t j = 0; j < m; j++) {
        if (ref->position[j] >= right[k]) {
            CU_ASSERT_FATAL(k > 0);
            CU_ASSERT_EQUAL(right[k], left[k - 1]);
            k--;
        }
        CU_ASSERT_FATAL(parent[k] >= 0 && (tsk_size_t) parent[k] < N);
        CU_ASSERT(ref->present[j * N + (tsk_size_t) parent[k]]);
        CU_ASSERT_EQUAL(match[j], ref->allele[j * N + (tsk_size_t) parent[k]]);
        expected += log(c[j]);
        CU_ASSERT(F[j * N + (tsk_size_t) parent[k]] > 0);
        if (j > 0 && ref->position[j] > left[k]) {
            CU_ASSERT(ref->continuous[j * N + (tsk_size_t) parent[k]]);
        }
    }
    CU_ASSERT_DOUBLE_EQUAL(ll, expected, 1e-9);
}

/* Run the forward and backward algorithms and check the matrices against
 * the reference implementation, and the allele probabilities against the
 * reference matrices. */
static void
check_forward_backward(fixture_t *self, const params_t *params, const tsls_allele_t *h)
{
    int ret;
    const tsk_size_t N = self->num_nodes;
    const tsk_size_t m = self->num_sites;
    double *F = test_malloc(m * N * sizeof(double));
    double *B = test_malloc(m * N * sizeof(double));
    double *c = test_malloc(m * sizeof(double));
    double *forward = test_malloc(N * sizeof(double));
    double *backward = test_malloc(N * sizeof(double));
    tsls_compressed_matrix_t fm, bm;
    tsk_size_t num_different = 0;
    double total;
    tsk_size_t j, u;

    fixture_matrix_alloc(self, &fm);
    fixture_matrix_alloc(self, &bm);
    ret = forward_run(&self->forward, params, h, &fm);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = backward_run(&self->backward, params, h, fm.normalisation_factor, &bm);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    reference_forward(&self->reference, params, h, F, c);
    reference_backward(&self->reference, params, h, c, B);
    check_sample_path(self, params, h, F, c);
    for (j = 0; j < m; j++) {
        CU_ASSERT(is_close(fm.normalisation_factor[j], c[j]));
        CU_ASSERT_EQUAL(bm.normalisation_factor[j], fm.normalisation_factor[j]);
        CU_ASSERT(fm.flags[j] == NULL);
        CU_ASSERT(bm.flags[j] == NULL);
        decode_site(self, &fm, j, forward);
        decode_site(self, &bm, j, backward);
        total = 0;
        for (u = 0; u < N; u++) {
            num_different += !is_close(forward[u], F[j * N + u]);
            num_different += !is_close(backward[u], B[j * N + u]);
            total += forward[u] * backward[u];
        }
        /* The probability of the haplotype, given each site's state */
        CU_ASSERT_DOUBLE_EQUAL(total, 1, 1e-9);
    }
    CU_ASSERT_EQUAL(num_different, 0);
    check_allele_probabilities(self, params, h, F, B, c);
    tsls_compressed_matrix_free(&fm);
    tsls_compressed_matrix_free(&bm);
    free(F);
    free(B);
    free(c);
    free(forward);
    free(backward);
}

/* Check all three algorithms against the reference implementation. */
static void
check_all(fixture_t *self, const params_t *params, const tsls_allele_t *h)
{
    check_viterbi(self, params, h);
    check_forward_backward(self, params, h);
}

/* Set h to a copy or a two-parent recombinant of nodes that are in the tree
 * at every site, with up to three sites changed and up to two missing. */
static void
make_query(const fixture_t *self, uint64_t *rng, tsls_allele_t *h)
{
    const tsk_size_t N = self->num_nodes;
    const tsk_size_t m = self->num_sites;
    const reference_t *reference = &self->reference;
    tsk_id_t *always = test_malloc(N * sizeof(tsk_id_t));
    tsk_size_t num_always = 0;
    tsk_size_t j, k, u, v, x, num_changed, num_missing;

    for (u = 0; u < N; u++) {
        j = 0;
        while (j < m && reference->present[j * N + u]) {
            j++;
        }
        if (j == m) {
            always[num_always] = (tsk_id_t) u;
            num_always++;
        }
    }
    CU_ASSERT_FATAL(num_always > 0);
    u = (tsk_size_t) always[rng_below(rng, num_always)];
    v = (tsk_size_t) always[rng_below(rng, num_always)];
    x = rng_below(rng, m);
    for (j = 0; j < m; j++) {
        h[j] = reference->allele[j * N + (j < x ? u : v)];
    }
    num_changed = rng_below(rng, 4);
    for (k = 0; k < num_changed; k++) {
        h[rng_below(rng, m)] = (tsls_allele_t) rng_below(rng, REFERENCE_NUM_ALLELES);
    }
    num_missing = rng_below(rng, 3);
    for (k = 0; k < num_missing; k++) {
        h[rng_below(rng, m)] = TSLS_MISSING_DATA;
    }
    free(always);
}

/* Fill in rates that vary by site, over several orders of magnitude. */
static void
random_rates(uint64_t *rng, tsk_size_t num_sites, double *rho_out, double *mu_out)
{
    tsk_size_t j;

    for (j = 0; j < num_sites; j++) {
        rho_out[j] = 0.5 * pow(10, -4 * rng_uniform(rng));
        /* Matching is the less likely emission when mu is above 1 / 4 */
        mu_out[j] = 0.3 * pow(10, -4 * rng_uniform(rng));
    }
}

static void
constant_rates(tsk_size_t num_sites, double rho_value, double mu_value, double *rho_out,
    double *mu_out)
{
    tsk_size_t j;

    for (j = 0; j < num_sites; j++) {
        rho_out[j] = rho_value;
        mu_out[j] = mu_value;
    }
}

static void
test_against_reference(void)
{
    const double num_trees_hint[] = { 0, 3, 12 };
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    tsls_allele_t h[MAX_TEST_SITES];
    fixture_t fixture;
    uint64_t rng;
    uint64_t seed;
    size_t j, k;
    tsk_size_t m;

    for (seed = 1; seed <= fixture_repetitions(3, 1); seed++) {
        for (j = 0; j < sizeof(num_trees_hint) / sizeof(*num_trees_hint); j++) {
            build_wf_ts(&fixture.ts, seed, num_trees_hint[j]);
            fixture_init(&fixture);
            m = fixture.num_sites;
            rng = seed + 100 * j;
            for (k = 0; k < 4; k++) {
                make_query(&fixture, &rng, h);
                constant_rates(m, 0.02, 0.01, rho_values, mu_values);
                check_all(&fixture, &params, h);
                random_rates(&rng, m, rho_values, mu_values);
                check_all(&fixture, &params, h);
            }
            CU_ASSERT(fixture.num_sparse_sites[VITERBI_SPARSE] > 0);
            if (num_trees_hint[j] == 0) {
                CU_ASSERT_EQUAL(tsk_treeseq_get_num_trees(&fixture.ts), 1);
                CU_ASSERT(fixture.num_sparse_sites[VITERBI_DEFAULT] > 0);
            } else {
                CU_ASSERT(tsk_treeseq_get_num_trees(&fixture.ts) > 1);
            }
            fixture_free(&fixture);
        }
    }
}

/* Check all three algorithms for a range of queries: the same allele (or
 * missing data) at every site, all A apart from one site, the haplotype of
 * each node, and random queries (see make_query). */
static void
check_queries(fixture_t *self, const params_t *params, uint64_t seed, int level)
{
    const tsk_size_t N = self->num_nodes;
    const tsk_size_t m = self->num_sites;
    const tsk_id_t end = (tsk_id_t) m;
    const tsk_size_t num_node_queries = TSK_MIN(N, 16);
    tsls_allele_t h[MAX_TEST_SITES];
    uint64_t rng = seed;
    tsk_size_t j, k, u;
    int allele;

    CU_ASSERT_FATAL(m <= MAX_TEST_SITES);
    for (allele = TSLS_MISSING_DATA; allele < REFERENCE_NUM_ALLELES; allele++) {
        for (j = 0; j < m; j++) {
            h[j] = (tsls_allele_t) allele;
        }
        check_viterbi_window(self, params, 0, end, h, level);
        check_forward_backward(self, params, h);
    }
    for (k = 0; k < TSK_MIN(m, 8); k++) {
        for (allele = TSLS_MISSING_DATA; allele < REFERENCE_NUM_ALLELES; allele++) {
            for (j = 0; j < m; j++) {
                h[j] = j == k ? (tsls_allele_t) allele : 0;
            }
            check_viterbi_window(self, params, 0, end, h, level);
            check_forward_backward(self, params, h);
        }
    }
    for (u = 0; u < num_node_queries; u++) {
        for (j = 0; j < m; j++) {
            h[j] = self->reference.allele[j * N + (N - 1 - u)];
        }
        check_viterbi_window(self, params, 0, end, h, level);
        check_forward_backward(self, params, h);
    }
    for (k = 0; k < 4; k++) {
        make_query(self, &rng, h);
        check_viterbi_window(self, params, 0, end, h, level);
        check_forward_backward(self, params, h);
    }
}

/* Check a range of queries with a range of parameters: rates from rare to
 * certain recombination and from rare mismatches to mismatches that are
 * more likely than matches, rates that vary by site, and flooring and
 * pruning that lose the best path. */
static void
check_fixture(fixture_t *self, uint64_t seed)
{
    const double rates[][2] = {
        { 0.1, 0.01 },
        { 0.1, 1e-4 },
        { 0.5, 1e-4 },
        { 1e-3, 0.1 },
        { 1, 0.01 },
        { 0.02, 0.3 },
    };
    const tsk_size_t m = self->num_sites;
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    uint64_t rng = seed;
    size_t j;

    for (j = 0; j < sizeof(rates) / sizeof(*rates); j++) {
        constant_rates(m, rates[j][0], rates[j][1], rho_values, mu_values);
        check_queries(self, &params, seed + j, CHECK_EXACT);
    }
    for (j = 0; j < 3; j++) {
        random_rates(&rng, m, rho_values, mu_values);
        check_queries(self, &params, seed + j, CHECK_EXACT);
    }
    /* A prune threshold above the odds of switching */
    constant_rates(m, 0.1, 1e-4, rho_values, mu_values);
    params.prune_threshold = 0.5;
    check_queries(self, &params, seed, CHECK_VALID);
}

/* The results of a Viterbi run */
typedef struct {
    size_t path_length;
    double left[MAX_TEST_SITES];
    double right[MAX_TEST_SITES];
    tsk_id_t parent[MAX_TEST_SITES];
    double left_min[MAX_TEST_SITES];
    double left_max[MAX_TEST_SITES];
    tsls_allele_t match[MAX_TEST_SITES];
} viterbi_result_t;

static void
run_viterbi(tsls_viterbi_t *viterbi, const params_t *params, tsk_id_t start,
    tsk_id_t end, const tsls_allele_t *h, viterbi_result_t *result)
{
    int ret;

    CU_ASSERT_FATAL(viterbi->state.index->num_sites <= MAX_TEST_SITES);
    memset(result, 0, sizeof(*result));
    ret = viterbi_run(viterbi, params, start, end, h, result->match,
        &result->path_length, result->left, result->right, result->parent,
        result->left_min, result->left_max, NULL);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
}

static void
verify_results_equal(const viterbi_result_t *a, const viterbi_result_t *b)
{
    CU_ASSERT_EQUAL_FATAL(a->path_length, b->path_length);
    CU_ASSERT_EQUAL(memcmp(a->left, b->left, a->path_length * sizeof(*a->left)), 0);
    CU_ASSERT_EQUAL(memcmp(a->right, b->right, a->path_length * sizeof(*a->right)), 0);
    CU_ASSERT_EQUAL(
        memcmp(a->parent, b->parent, a->path_length * sizeof(*a->parent)), 0);
    CU_ASSERT_EQUAL(
        memcmp(a->left_min, b->left_min, a->path_length * sizeof(*a->left_min)), 0);
    CU_ASSERT_EQUAL(
        memcmp(a->left_max, b->left_max, a->path_length * sizeof(*a->left_max)), 0);
    CU_ASSERT_EQUAL(memcmp(a->match, b->match, sizeof(a->match)), 0);
}

/* The forest of build_forest_ts with ancestral state A at every site, and
 * the specified number of isolated nodes after its nodes. The haplotype of
 * node 1 is C, A, A, A, which no other node has. */
static void
build_plain_forest_ts(tsk_treeseq_t *ts, tsk_size_t num_isolated, bool sites)
{
    const double forest_time[] = { 0, 0, 0, 1, 2, 4, 3 };
    const edge_spec_t edges[] = {
        { 0, 10, 3, 0 },
        { 0, 10, 3, 1 },
        { 0, 10, 4, 2 },
        { 5, 10, 6, 3 },
        { 5, 10, 6, 4 },
    };
    const double position[] = { 1, 3, 6, 8 };
    const mutation_spec_t mutations[] = {
        { 0, 3, "C" },
        { 0, 2, "G" },
        { 2, 0, "G" },
        { 3, 6, "T" },
        { 3, 1, "A" },
    };
    const tsk_size_t num_nodes = 7 + num_isolated;
    double *time = test_malloc(num_nodes * sizeof(double));
    tsk_size_t j;

    for (j = 0; j < num_nodes; j++) {
        time[j] = j < 7 ? forest_time[j] : 0;
    }
    build_ts(ts, 10, num_nodes, time, 5, edges, sites ? 4 : 0, position, sites ? 5 : 0,
        mutations);
    free(time);
}

static void
test_blockalloc(void)
{
    int ret, j;
    tsls_blockalloc_t alloc;
    char *p, *q;

    ret = tsls_blockalloc_init(&alloc, 0);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_PARAM_VALUE);
    tsls_blockalloc_free(&alloc);

    ret = tsls_blockalloc_init(&alloc, 64);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_EQUAL(alloc.num_chunks, 1);
    CU_ASSERT_EQUAL(alloc.total_size, 64 + sizeof(void *));
    /* A request for more than a chunk fails */
    p = tsls_blockalloc_get(&alloc, 65);
    CU_ASSERT(p == NULL);
    p = tsls_blockalloc_get(&alloc, 48);
    CU_ASSERT_FATAL(p != NULL);
    memset(p, 1, 48);
    /* The rest of the chunk */
    q = tsls_blockalloc_get(&alloc, 16);
    CU_ASSERT(q == p + 48);
    CU_ASSERT_EQUAL(alloc.num_chunks, 1);
    /* A request that doesn't fit in the chunk starts a new one */
    q = tsls_blockalloc_get(&alloc, 1);
    CU_ASSERT_FATAL(q != NULL);
    CU_ASSERT_EQUAL(alloc.num_chunks, 2);
    CU_ASSERT_EQUAL(alloc.total_allocated, 65);
    for (j = 0; j < 4; j++) {
        q = tsls_blockalloc_get(&alloc, 64);
        CU_ASSERT_FATAL(q != NULL);
        memset(q, 2, 64);
    }
    CU_ASSERT_EQUAL(alloc.num_chunks, 6);
    CU_ASSERT_EQUAL(alloc.total_size, 6 * (64 + sizeof(void *)));
    CU_ASSERT_EQUAL(p[0], 1);
    CU_ASSERT_EQUAL(p[47], 1);

    /* After a reset the chunks are used again */
    ret = tsls_blockalloc_reset(&alloc);
    CU_ASSERT_EQUAL(ret, 0);
    CU_ASSERT_EQUAL(alloc.total_allocated, 0);
    q = tsls_blockalloc_get(&alloc, 64);
    CU_ASSERT(q == p);
    q = tsls_blockalloc_get(&alloc, 64);
    CU_ASSERT_FATAL(q != NULL);
    CU_ASSERT_EQUAL(alloc.num_chunks, 6);
    CU_ASSERT_EQUAL(alloc.total_allocated, 128);
    tsls_blockalloc_print_state(&alloc, _devnull);
    tsls_blockalloc_free(&alloc);
}

/* Structs that were never allocated (as after a failed allocation) can be
 * freed. */
static void
test_free_zeroed(void)
{
    tsls_viterbi_t viterbi;
    tsls_index_t index;
    tsls_compressed_matrix_t matrix;

    memset(&viterbi, 0, sizeof(viterbi));
    memset(&index, 0, sizeof(index));
    memset(&matrix, 0, sizeof(matrix));
    CU_ASSERT_EQUAL(tsls_viterbi_free(&viterbi), 0);
    CU_ASSERT_EQUAL(tsls_index_free(&index), 0);
    CU_ASSERT_EQUAL(tsls_compressed_matrix_free(&matrix), 0);
}

static void
test_many_alleles(void)
{
    int ret;
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_viterbi_t viterbi;
    const double time[] = { 0, 1 };
    const edge_spec_t edges[] = { { 0, 1, 1, 0 } };
    const double position[] = { 0.5 };
    char names[TSLS_MAX_ALLELES][8];
    mutation_spec_t mutations[TSLS_MAX_ALLELES];
    const char *listed[] = { "d001", "A", "d000" };
    const char *missing_ancestral[] = { "d001", "d000" };
    tsk_size_t num_listed[] = { 3 };
    tsls_allele_t h[1], match[1];
    double left[1], right[1], left_min[1], left_max[1];
    tsk_id_t parent[1];
    size_t path_length;
    double rho_values[] = { 0.1 };
    double mu_values[] = { 1e-3 };
    params_t params = { rho_values, mu_values, 0, 0, false };
    tsk_size_t j;

    for (j = 0; j < TSLS_MAX_ALLELES; j++) {
        snprintf(names[j], sizeof(names[j]), "d%03d", (int) j);
        mutations[j].site = 0;
        mutations[j].node = 0;
        mutations[j].derived_state = names[j];
    }

    /* The ancestral state and 126 derived states, on the same node: as many
     * alleles as a site can have */
    build_ts(&ts, 1, 2, time, 1, edges, 1, position, TSLS_MAX_ALLELES - 1, mutations);
    ret = tsls_index_init(&index, &ts, NULL, NULL);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_EQUAL(index.num_alleles[0], TSLS_MAX_ALLELES);
    CU_ASSERT_EQUAL(index.ancestral_state[0], 0);
    for (j = 0; j < TSLS_MAX_ALLELES - 1; j++) {
        CU_ASSERT_EQUAL(index.mutation_node[j], 0);
        CU_ASSERT_EQUAL(index.mutation_derived_state[j], (tsls_allele_t) (j + 1));
    }
    /* Node 0 has the state of its last mutation */
    ret = tsls_viterbi_alloc(
        &viterbi, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    h[0] = TSLS_MAX_ALLELES - 1;
    ret = viterbi_run(&viterbi, &params, 0, 1, h, match, &path_length, left, right,
        parent, left_min, left_max, NULL);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_EQUAL(path_length, 1);
    CU_ASSERT_EQUAL(parent[0], 0);
    CU_ASSERT_EQUAL(match[0], TSLS_MAX_ALLELES - 1);
    h[0] = TSLS_MAX_ALLELES;
    ret = viterbi_run(&viterbi, &params, 0, 1, h, match, &path_length, left, right,
        parent, left_min, left_max, NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_HAPLOTYPE_ALLELE);
    tsls_viterbi_free(&viterbi);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);

    /* One more is too many */
    build_ts(&ts, 1, 2, time, 1, edges, 1, position, TSLS_MAX_ALLELES, mutations);
    ret = tsls_index_init(&index, &ts, NULL, NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_TOO_MANY_ALLELES);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);

    /* Alleles of several characters in a list */
    build_ts(&ts, 1, 2, time, 1, edges, 1, position, 2, mutations);
    ret = tsls_index_init(&index, &ts, listed, num_listed);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_EQUAL(index.num_alleles[0], 3);
    CU_ASSERT_EQUAL(index.ancestral_state[0], 1);
    CU_ASSERT_EQUAL(index.mutation_derived_state[0], 2);
    CU_ASSERT_EQUAL(index.mutation_derived_state[1], 0);
    tsls_index_free(&index);
    /* The ancestral state must be in the list */
    num_listed[0] = 2;
    ret = tsls_index_init(&index, &ts, missing_ancestral, num_listed);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_UNKNOWN_ALLELE);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

static void
test_no_sites(void)
{
    int ret;
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_viterbi_t viterbi;
    tsls_forward_t forward;
    tsls_backward_t backward;
    tsls_allele_probabilities_t allele_probabilities;
    tsls_compressed_matrix_t matrix;
    params_t params = { rho, mu, 0, 0, false };
    tsls_allele_t h[1] = { 0 };
    tsls_allele_t match[1];
    double norm[1] = { 1 };
    double left[1], right[1], left_min[1], left_max[1];
    tsk_id_t parent[1];
    size_t path_length;

    build_plain_forest_ts(&ts, 0, false);
    CU_ASSERT_EQUAL_FATAL(tsk_treeseq_get_num_sites(&ts), 0);
    ret = tsls_index_init(&index, &ts, NULL, NULL);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_viterbi_alloc(
        &viterbi, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_forward_alloc(
        &forward, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_backward_alloc(
        &backward, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_compressed_matrix_alloc(&matrix, 0, 1024);
    CU_ASSERT_EQUAL_FATAL(ret, 0);

    /* There is nothing to do for forward and backward, and no window for
     * Viterbi */
    ret = forward_run(&forward, &params, h, &matrix);
    CU_ASSERT_EQUAL(ret, 0);
    ret = backward_run(&backward, &params, h, norm, &matrix);
    CU_ASSERT_EQUAL(ret, 0);
    CU_ASSERT_EQUAL(tsls_compressed_matrix_get_total_values(&matrix), 0);
    ret = tsls_allele_probabilities_alloc(
        &allele_probabilities, &index, TSLS_MODEL_ALL_NODES);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_allele_probabilities_run(
        &allele_probabilities, h, rho, mu, 1, norm, left);
    CU_ASSERT_EQUAL(ret, 0);
    CU_ASSERT_EQUAL(norm[0], 1);
    tsls_allele_probabilities_free(&allele_probabilities);
    ret = viterbi_run(&viterbi, &params, 0, 0, h, match, &path_length, left, right,
        parent, left_min, left_max, NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_SITE_RANGE);
    ret = viterbi_run(&viterbi, &params, 0, 1, h, match, &path_length, left, right,
        parent, left_min, left_max, NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_SITE_RANGE);
    CU_ASSERT_EQUAL(tsls_viterbi_get_mean_traceback_size(&viterbi), 0);
    CU_ASSERT_EQUAL(tsls_viterbi_get_mean_delta_size(&viterbi), 0);
    CU_ASSERT_EQUAL(tsls_viterbi_get_mean_num_values(&viterbi), 0);
    CU_ASSERT_EQUAL(tsls_viterbi_get_mean_num_updated(&viterbi), 0);

    tsls_compressed_matrix_free(&matrix);
    tsls_viterbi_free(&viterbi);
    tsls_forward_free(&forward);
    tsls_backward_free(&backward);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

static void
test_bad_arguments(void)
{
    int ret;
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_viterbi_t viterbi;
    tsls_forward_t forward;
    tsls_backward_t backward;
    tsls_allele_probabilities_t allele_probabilities;
    tsls_compressed_matrix_t matrix;
    params_t params = { rho, mu, 0, 0, false };
    const int bad_models[] = { -1, 3, 100 };
    tsls_allele_t h[] = { 1, 0, 0, 0 };
    tsls_allele_t low_h[] = { 1, -2, 0, 0 };
    double norm[] = { 1, 1, 1, 1 };
    viterbi_result_t result;
    const tsk_id_t bad_windows[][2]
        = { { -1, 4 }, { 0, 5 }, { 2, 2 }, { 3, 2 }, { 4, 5 } };
    size_t j;

    build_plain_forest_ts(&ts, 0, true);
    ret = index_init_acgt(&index, &ts);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    /* A model that there isn't: what is left can be freed */
    for (j = 0; j < sizeof(bad_models) / sizeof(*bad_models); j++) {
        ret = tsls_viterbi_alloc(&viterbi, &index, bad_models[j], 0);
        CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_PARAM_VALUE);
        tsls_viterbi_free(&viterbi);
        ret = tsls_allele_probabilities_alloc(
            &allele_probabilities, &index, bad_models[j]);
        CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_PARAM_VALUE);
        tsls_allele_probabilities_free(&allele_probabilities);
    }
    /* Without the extended checks that the other tests run with */
    ret = tsls_viterbi_alloc(&viterbi, &index, TSLS_MODEL_ALL_NODES, 0);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_forward_alloc(&forward, &index, TSLS_MODEL_ALL_NODES, 0);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_backward_alloc(&backward, &index, TSLS_MODEL_ALL_NODES, 0);
    CU_ASSERT_EQUAL_FATAL(ret, 0);

    for (j = 0; j < sizeof(bad_windows) / sizeof(*bad_windows); j++) {
        ret = viterbi_run(&viterbi, &params, bad_windows[j][0], bad_windows[j][1], h,
            result.match, &result.path_length, result.left, result.right, result.parent,
            result.left_min, result.left_max, NULL);
        CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_SITE_RANGE);
    }

    /* Alleles below the missing data value */
    ret = tsls_compressed_matrix_alloc(&matrix, 4, 1024);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = viterbi_run(&viterbi, &params, 0, 4, low_h, result.match, &result.path_length,
        result.left, result.right, result.parent, result.left_min, result.left_max,
        NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_HAPLOTYPE_ALLELE);
    ret = forward_run(&forward, &params, low_h, &matrix);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_HAPLOTYPE_ALLELE);
    ret = backward_run(&backward, &params, low_h, norm, &matrix);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_HAPLOTYPE_ALLELE);
    /* Only the alleles in the window are read */
    run_viterbi(&viterbi, &params, 2, 4, low_h, &result);
    CU_ASSERT_EQUAL(result.path_length, 1);
    tsls_compressed_matrix_free(&matrix);

    /* A matrix for a different number of sites */
    ret = tsls_compressed_matrix_alloc(&matrix, 3, 1024);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = viterbi_run(&viterbi, &params, 0, 3, h, result.match, &result.path_length,
        result.left, result.right, result.parent, result.left_min, result.left_max,
        &matrix);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_SITE_RANGE);
    ret = forward_run(&forward, &params, h, &matrix);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_SITE_RANGE);
    ret = backward_run(&backward, &params, h, norm, &matrix);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_SITE_RANGE);
    tsls_compressed_matrix_free(&matrix);

    ret = tsls_viterbi_set_sparse_min_sites(&viterbi, 0);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_PARAM_VALUE);
    ret = tsls_viterbi_set_sparse_min_sites(&viterbi, -1);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_PARAM_VALUE);
    CU_ASSERT_EQUAL(viterbi.sparse_min_sites, 16);
    ret = tsls_viterbi_set_sparse_min_sites(&viterbi, 1);
    CU_ASSERT_EQUAL(ret, 0);
    CU_ASSERT_EQUAL(viterbi.sparse_min_sites, 1);

    /* The HMM still works after the errors: node 1 is copied */
    run_viterbi(&viterbi, &params, 0, 4, h, &result);
    CU_ASSERT_EQUAL(result.path_length, 1);
    CU_ASSERT_EQUAL(result.parent[0], 1);
    CU_ASSERT_EQUAL(result.left[0], 0);
    CU_ASSERT_EQUAL(result.right[0], 10);
    CU_ASSERT_EQUAL(memcmp(result.match, h, sizeof(h)), 0);

    tsls_viterbi_free(&viterbi);
    tsls_forward_free(&forward);
    tsls_backward_free(&backward);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

static void
test_match_impossible(void)
{
    int ret;
    /* Nodes 0 and 1 below node 2 on [0, 4) and [8, 12), and no nodes in
     * the tree between, where there is a site */
    const double time[] = { 0, 0, 1 };
    const edge_spec_t edges[] = {
        { 0, 4, 2, 0 },
        { 0, 4, 2, 1 },
        { 8, 12, 2, 0 },
        { 8, 12, 2, 1 },
    };
    const double position[] = { 2, 6, 10 };
    const mutation_spec_t mutations[] = { { 0, 0, "C" }, { 2, 1, "G" } };
    double rho_values[] = { 0.1, 0.1, 0.1, 0.1 };
    double mu_values[] = { 0.01, 0.01, 0.01, 0.01 };
    double norm[] = { 1, 1, 1, 1 };
    params_t params = { rho_values, mu_values, 0, 0, false };
    tsls_allele_t h[] = { 1, 0, 2, 0 };
    tsls_allele_t missing[] = { 1, TSLS_MISSING_DATA, 2, 0 };
    double Q[4 * REFERENCE_NUM_ALLELES], log_likelihood;
    tsls_compressed_matrix_t matrix;
    viterbi_result_t result;
    fixture_t fixture;
    tsls_viterbi_t *viterbi = &fixture.viterbi[VITERBI_DEFAULT];
    const double extreme[] = { 0, 1, 1.5, -1 };
    size_t j;

    build_ts(&fixture.ts, 12, 3, time, 4, edges, 3, position, 2, mutations);
    fixture_init(&fixture);
    fixture_matrix_alloc(&fixture, &matrix);

    ret = viterbi_run(viterbi, &params, 0, 3, h, result.match, &result.path_length,
        result.left, result.right, result.parent, result.left_min, result.left_max,
        NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_MATCH_IMPOSSIBLE);
    ret = forward_run(&fixture.forward, &params, h, &matrix);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_MATCH_IMPOSSIBLE);
    ret = path_sampler_run(&fixture.path_sampler, &params, 0, 3, h, result.match,
        &result.path_length, result.left, result.right, result.parent, &log_likelihood);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_ZERO_PATH_WEIGHT);
    /* With or without an allele at the site that has no nodes */
    ret = tsls_allele_probabilities_run(&fixture.allele_probabilities, h, rho_values,
        mu_values, REFERENCE_NUM_ALLELES, norm, Q);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_MATCH_IMPOSSIBLE);
    ret = tsls_allele_probabilities_run(&fixture.allele_probabilities, missing,
        rho_values, mu_values, REFERENCE_NUM_ALLELES, norm, Q);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_MATCH_IMPOSSIBLE);
    /* The error says why, if the rates there are extreme */
    rho_values[1] = 0;
    ret = viterbi_run(viterbi, &params, 0, 3, h, result.match, &result.path_length,
        result.left, result.right, result.parent, result.left_min, result.left_max,
        NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_MATCH_IMPOSSIBLE_ZERO_RECOMB_PRECISION);
    for (j = 0; j < sizeof(extreme) / sizeof(*extreme); j++) {
        mu_values[1] = extreme[j];
        ret = viterbi_run(viterbi, &params, 0, 3, h, result.match, &result.path_length,
            result.left, result.right, result.parent, result.left_min, result.left_max,
            NULL);
        CU_ASSERT_EQUAL(ret, TSLS_ERR_MATCH_IMPOSSIBLE_EXTREME_MUTATION_PROBA);
    }
    rho_values[1] = 0.1;
    mu_values[1] = 0.01;

    /* The sites on either side can be matched */
    check_viterbi_window(&fixture, &params, 0, 1, h, CHECK_EXACT);
    check_viterbi_window(&fixture, &params, 2, 3, h, CHECK_EXACT);

    /* The backward algorithm has no nodes to give values at the site,
     * which is not an error */
    ret = backward_run(&fixture.backward, &params, h, norm, &matrix);
    CU_ASSERT_EQUAL(ret, 0);
    CU_ASSERT(matrix.num_values[0] > 0);
    CU_ASSERT_EQUAL(matrix.num_values[1], 0);
    CU_ASSERT(matrix.num_values[2] > 0);
    tsls_compressed_matrix_free(&matrix);
    fixture_free(&fixture);

    /* A mismatch probability that isn't a number makes every emission
     * impossible */
    build_plain_forest_ts(&fixture.ts, 0, true);
    fixture_init(&fixture);
    mu_values[2] = NAN;
    ret = viterbi_run(viterbi, &params, 0, 4, h, result.match, &result.path_length,
        result.left, result.right, result.parent, result.left_min, result.left_max,
        NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_MATCH_IMPOSSIBLE);
    rho_values[2] = 0;
    ret = viterbi_run(viterbi, &params, 0, 4, h, result.match, &result.path_length,
        result.left, result.right, result.parent, result.left_min, result.left_max,
        NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_MATCH_IMPOSSIBLE_ZERO_RECOMB_PRECISION);
    /* The site is outside this window */
    check_viterbi_window(&fixture, &params, 0, 2, h, CHECK_EXACT);
    mu_values[2] = 0.01;

    /* The rates are not checked. With a recombination probability above
     * n / (n - 1) there is no probability of staying, so the path switches
     * at every site. */
    for (j = 0; j < 4; j++) {
        rho_values[j] = 2;
    }
    run_viterbi(viterbi, &params, 0, 4, h, &result);
    CU_ASSERT_EQUAL(result.path_length, 4);
    fixture_free(&fixture);
}

/* Three trees, with breakpoints at 2 and 8, in which nodes enter and leave
 * in each of the ways that there are. Nodes R and Q, with their subtrees,
 * are joined by T0 in the first tree and T in the last, and are both roots
 * in the middle tree. c moves from below a to below b at 2; x1 is only in
 * the middle tree; k is replaced by k2 at 8; and z is never in a tree. */
enum {
    TR_C,
    TR_D,
    TR_E,
    TR_X1,
    TR_K,
    TR_K2,
    TR_Z,
    TR_A,
    TR_B,
    TR_R,
    TR_Q,
    TR_T0,
    TR_T,
    TR_NUM_NODES
};

static void
build_transitions_ts(tsk_treeseq_t *ts)
{
    const double time[TR_NUM_NODES] = { 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 3 };
    const edge_spec_t edges[] = {
        { 0, 10, TR_R, TR_A },
        { 0, 10, TR_R, TR_B },
        { 0, 10, TR_A, TR_D },
        { 0, 10, TR_B, TR_E },
        { 0, 2, TR_A, TR_C },
        { 2, 10, TR_B, TR_C },
        { 2, 8, TR_A, TR_X1 },
        { 0, 8, TR_Q, TR_K },
        { 8, 10, TR_Q, TR_K2 },
        { 0, 2, TR_T0, TR_R },
        { 0, 2, TR_T0, TR_Q },
        { 8, 10, TR_T, TR_R },
        { 8, 10, TR_T, TR_Q },
    };
    /* Sites at the start of the sequence and on a breakpoint */
    const double position[] = { 0, 1, 2, 4, 6, 9 };
    const mutation_spec_t mutations[] = {
        { 0, TR_A, "C" },
        /* On nodes that are not in the tree at the site */
        { 1, TR_Z, "C" },
        { 1, TR_X1, "G" },
        { 1, TR_D, "T" },
        { 2, TR_C, "G" },
        { 3, TR_B, "T" },
        { 3, TR_X1, "C" },
        /* Only k has this state */
        { 4, TR_K, "T" },
        { 5, TR_K2, "C" },
        { 5, TR_R, "G" },
    };

    build_ts(ts, 10, TR_NUM_NODES, time, sizeof(edges) / sizeof(*edges), edges, 6,
        position, sizeof(mutations) / sizeof(*mutations), mutations);
}

/* The best node of a site can leave the tree and enter it again before the
 * next site, when a tree between them has no sites. It can then only be
 * reached by a switch, so it is no longer the best, which a sparse site
 * would otherwise take it to be. Node 3 is in the first and last trees and
 * not in the middle one: its children 0 and 1 are those of node 4 there.
 * Node 5 is the root, with the other child 2, in every tree. */
static void
test_best_node_returns(void)
{
    const double time[] = { 0, 0, 0, 1, 1.5, 2 };
    const edge_spec_t edges[] = {
        { 0, 4, 3, 0 },
        { 0, 4, 3, 1 },
        { 8, 12, 3, 0 },
        { 8, 12, 3, 1 },
        { 4, 8, 4, 0 },
        { 4, 8, 4, 1 },
        { 0, 4, 5, 3 },
        { 8, 12, 5, 3 },
        { 4, 8, 5, 4 },
        { 0, 12, 5, 2 },
    };
    /* Two sites in the first tree and two in the last */
    const double position[] = { 1, 3, 9, 11 };
    /* Nodes 1 and 3 have the same alleles in the first tree, and differ at
     * the first site of the last tree. The other nodes differ from node 3
     * at two sites or more. */
    const mutation_spec_t mutations[] = {
        { 0, 3, "C" },
        { 1, 0, "G" },
        { 2, 1, "G" },
        { 3, 3, "C" },
        { 3, 0, "T" },
    };
    /* The haplotype of node 3 */
    const tsls_allele_t h_3[] = { 1, 0, 0, 1 };
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    tsls_allele_t h[MAX_TEST_SITES];
    viterbi_result_t result;
    fixture_t fixture;
    uint64_t rng = 1;
    int j;

    build_ts(&fixture.ts, 12, 6, time, sizeof(edges) / sizeof(*edges), edges, 4,
        position, sizeof(mutations) / sizeof(*mutations), mutations);
    fixture_init(&fixture);
    CU_ASSERT_EQUAL_FATAL(tsk_treeseq_get_num_trees(&fixture.ts), 3);

    /* A switch costs more than a mismatch, so node 1 is copied throughout,
     * with a mismatch at the first site of the last tree */
    constant_rates(4, 0.05, 0.02, rho_values, mu_values);
    check_viterbi(&fixture, &params, h_3);
    for (j = 0; j < NUM_VITERBI; j++) {
        run_viterbi(&fixture.viterbi[j], &params, 0, 4, h_3, &result);
        if (fixture.model == TSLS_MODEL_CONSERVING) {
            /* The switch that node 3 makes as it leaves the tree is
             * forced, and costs less than a mismatch */
            CU_ASSERT_EQUAL_FATAL(result.path_length, 2);
            CU_ASSERT_EQUAL(result.parent[0], 3);
            CU_ASSERT_EQUAL(result.parent[1], 3);
            CU_ASSERT_EQUAL(result.left[0], 9);
        } else {
            CU_ASSERT_EQUAL_FATAL(result.path_length, 1);
            CU_ASSERT_EQUAL(result.parent[0], 1);
        }
    }

    /* A switch costs less than a mismatch, so node 3 is copied in the last
     * tree, after a switch from it or from node 1 */
    constant_rates(4, 0.5, 0.01, rho_values, mu_values);
    check_viterbi(&fixture, &params, h_3);
    for (j = 0; j < NUM_VITERBI; j++) {
        run_viterbi(&fixture.viterbi[j], &params, 0, 4, h_3, &result);
        CU_ASSERT_EQUAL_FATAL(result.path_length, 2);
        CU_ASSERT_EQUAL(result.parent[0], 3);
        CU_ASSERT_EQUAL(result.left[0], 9);
        CU_ASSERT(result.parent[1] == 1 || result.parent[1] == 3);
    }

    for (j = 0; j < 20; j++) {
        make_query(&fixture, &rng, h);
        constant_rates(4, 0.05, 0.02, rho_values, mu_values);
        check_viterbi(&fixture, &params, h);
        constant_rates(4, 0.5, 0.01, rho_values, mu_values);
        check_viterbi(&fixture, &params, h);
    }
    fixture_free(&fixture);
}

/* The number of nodes in the tree at each site counts the nodes with a
 * parent or a child there, and no others. */
static void
test_num_tree_nodes(void)
{
    int ret;
    tsk_treeseq_t ts;
    tsls_index_t index;
    fixture_t fixture;
    tsk_size_t j;
    /* Node 5 is never in a tree, and node 6 only in the second */
    const tsk_size_t forest[] = { 5, 5, 6, 6, 6 };
    /* Nodes 0 and 1 below node 2 on [0, 4), no nodes on [4, 8), node 0
     * below node 3 on [8, 12), and node 1 below node 2 again on [10, 12).
     * Sites on both sides of each breakpoint, and on two of them. */
    const double time[] = { 0, 0, 1, 1 };
    const edge_spec_t edges[] = {
        { 0, 4, 2, 0 },
        { 0, 4, 2, 1 },
        { 8, 12, 3, 0 },
        { 10, 12, 2, 1 },
    };
    const double position[] = { 0, 3, 4, 7, 8, 9, 10, 11 };
    const tsk_size_t expected[] = { 3, 3, 0, 0, 2, 2, 4, 4 };

    build_forest_ts(&ts, true);
    ret = tsls_index_init(&index, &ts, NULL, NULL);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    for (j = 0; j < 5; j++) {
        CU_ASSERT_EQUAL(index.num_tree_nodes[j], forest[j]);
    }
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);

    build_ts(&ts, 12, 4, time, 4, edges, 8, position, 0, NULL);
    CU_ASSERT_EQUAL_FATAL(tsk_treeseq_get_num_trees(&ts), 4);
    ret = tsls_index_init(&index, &ts, NULL, NULL);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    for (j = 0; j < 8; j++) {
        CU_ASSERT_EQUAL(index.num_tree_nodes[j], expected[j]);
    }
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);

    /* Nodes enter and leave in every way, and the fixture checks the
     * counts against the reference */
    build_transitions_ts(&fixture.ts);
    fixture_init(&fixture);
    for (j = 0; j < fixture.num_sites; j++) {
        CU_ASSERT_EQUAL(fixture.index.num_tree_nodes[j], 9);
    }
    fixture_free(&fixture);
}

static void
test_tree_transitions(void)
{
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    /* The haplotype of k, which leaves the tree before the last site */
    const tsls_allele_t h_k[] = { 0, 0, 0, 0, 3, 0 };
    tsls_allele_t h[MAX_TEST_SITES];
    viterbi_result_t result;
    fixture_t fixture;
    uint64_t rng = 1;
    tsk_id_t start, end;
    int j;

    build_transitions_ts(&fixture.ts);
    fixture_init(&fixture);
    CU_ASSERT_EQUAL_FATAL(tsk_treeseq_get_num_trees(&fixture.ts), 3);
    check_fixture(&fixture, 1);

    /* Every window, so that the first tree is found from both ends of the
     * sequence, with edges that end before it and edges that start after
     * it */
    constant_rates(6, 0.1, 0.01, rho_values, mu_values);
    for (j = 0; j < (int) fixture_repetitions(8, 2); j++) {
        make_query(&fixture, &rng, h);
        for (start = 0; start < 6; start++) {
            for (end = start + 1; end <= 6; end++) {
                check_viterbi_window(&fixture, &params, start, end, h, CHECK_EXACT);
                check_viterbi_window(&fixture, &params, start, end, h_k, CHECK_EXACT);
            }
        }
    }

    /* Switching is cheaper than a mismatch, so k is copied while it is in
     * the tree, and then a node without a mutation at the last site */
    constant_rates(6, 0.5, 0.01, rho_values, mu_values);
    for (j = 0; j < NUM_VITERBI; j++) {
        run_viterbi(&fixture.viterbi[j], &params, 0, 6, h_k, &result);
        CU_ASSERT_EQUAL_FATAL(result.path_length, 2);
        CU_ASSERT(result.parent[0] == TR_Q || result.parent[0] == TR_T);
        CU_ASSERT_EQUAL(result.left[0], 9);
        CU_ASSERT_EQUAL(result.right[0], 10);
        CU_ASSERT_EQUAL(result.parent[1], TR_K);
        CU_ASSERT_EQUAL(result.left[1], 0);
        CU_ASSERT_EQUAL(result.right[1], 9);
        CU_ASSERT_EQUAL(memcmp(result.match, h_k, sizeof(h_k)), 0);
    }
    fixture_free(&fixture);
}

#define RANGE_NUM_SITES 12

/* Node 0 is the root and nodes 1 and 2 are leaves, with a site at each of
 * the positions 0 to 11, and the specified edges. Nodes 1 and 2 have C at
 * sites 1, 4, 10 and 11, node 1 at site 2 and node 2 at site 9. The other
 * nodes have no mutations. */
static void
build_range_ts(tsk_treeseq_t *ts, tsk_size_t num_edges, const edge_spec_t *edges)
{
    const double time[] = { 2, 0, 0, 1, 0.5 };
    const tsk_id_t shared[] = { 1, 4, 10, 11 };
    double position[RANGE_NUM_SITES];
    mutation_spec_t mutations[10];
    tsk_size_t j;

    for (j = 0; j < RANGE_NUM_SITES; j++) {
        position[j] = (double) j;
    }
    for (j = 0; j < 4; j++) {
        mutations[2 * j].site = shared[j];
        mutations[2 * j].node = 1;
        mutations[2 * j].derived_state = "C";
        mutations[2 * j + 1].site = shared[j];
        mutations[2 * j + 1].node = 2;
        mutations[2 * j + 1].derived_state = "C";
    }
    mutations[8].site = 2;
    mutations[8].node = 1;
    mutations[8].derived_state = "C";
    mutations[9].site = 9;
    mutations[9].node = 2;
    mutations[9].derived_state = "C";
    build_ts(ts, RANGE_NUM_SITES, 5, time, num_edges, edges, RANGE_NUM_SITES, position,
        10, mutations);
}

/* The range of positions that a breakpoint of the path can have. The query
 * has the allele of node 1 at site 2 and of node 2 at site 9, the only
 * sites at which they differ, so that it copies node 1 and then node 2,
 * with the breakpoint at any of the sites 3 to 9 if both are in the tree
 * throughout. At sites 0 and 6 the query has an allele that neither has.
 * The costs of nodes 1 and 2 at site 6 are sums of the same terms in a
 * different order, which rounding can make differ: Viterbi then puts the
 * breakpoint at site 6 rather than the last site it can be at, and the
 * last is found by moving it. */
static void
test_breakpoint_ranges(void)
{
    const edge_spec_t one_tree[] = { { 0, 12, 0, 1 }, { 0, 12, 0, 2 } };
    /* Node 4 moves at 5.5 and 7.5, so the trees change around site 6 */
    const edge_spec_t trees_change[] = {
        { 0, 12, 0, 1 },
        { 0, 12, 0, 2 },
        { 0, 12, 0, 3 },
        { 0, 5.5, 3, 4 },
        { 5.5, 7.5, 0, 4 },
        { 7.5, 12, 3, 4 },
    };
    /* Node 1 is not in the tree from 7.5, so is last copied at site 7 */
    const edge_spec_t left_node_leaves[] = { { 0, 7.5, 0, 1 }, { 0, 12, 0, 2 } };
    /* Node 1 is not in the tree between sites 5 and 6, so copying it at
     * both needs a switch */
    const edge_spec_t left_node_gap[] = {
        { 0, 5.2, 0, 1 },
        { 5.6, 12, 0, 1 },
        { 0, 12, 0, 2 },
    };
    /* Node 2 is not in the tree before 3.5, so is first copied at site 4 */
    const edge_spec_t right_node_enters[] = { { 0, 12, 0, 1 }, { 3.5, 12, 0, 2 } };
    /* Node 2 is not in the tree between sites 4 and 5 */
    const edge_spec_t right_node_gap[] = {
        { 0, 12, 0, 1 },
        { 0, 4.2, 0, 2 },
        { 4.6, 12, 0, 2 },
    };
    /* The edges of each example, the first and last sites that the
     * breakpoint can be at, and whether rounding moves the breakpoint */
    const struct {
        const edge_spec_t *edges;
        tsk_size_t num_edges;
        double first;
        double last;
        bool rounding;
    } examples[] = {
        { one_tree, 2, 3, 9, true },
        { trees_change, 6, 3, 9, true },
        { left_node_leaves, 2, 3, 8, true },
        { left_node_gap, 3, 3, 6, false },
        { right_node_enters, 2, 4, 9, true },
        { right_node_gap, 3, 5, 9, true },
    };
    const tsls_allele_t h[] = { 1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1 };
    double rho_values[RANGE_NUM_SITES], mu_values[RANGE_NUM_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    viterbi_result_t result;
    fixture_t fixture;
    uint64_t rng = 1;
    double rho_value, mu_value, first;
    tsk_size_t j;
    int k, num_before_last;
    bool rounding;

    for (j = 0; j < sizeof(examples) / sizeof(*examples); j++) {
        build_range_ts(&fixture.ts, examples[j].num_edges, examples[j].edges);
        fixture_init(&fixture);
        first = examples[j].first;
        rounding = examples[j].rounding;
        if (fixture.model != TSLS_MODEL_ALL_NODES
            && examples[j].edges == left_node_leaves) {
            /* A switch into site 8 chooses among the two nodes that are
             * left in the tree, so it costs less than a switch into the
             * sites before, and the breakpoint can only be there */
            first = 8;
            rounding = false;
        }
        if (fixture.model == TSLS_MODEL_CONSERVING
            && examples[j].edges == left_node_gap) {
            /* The switch out of node 1 into site 6 is forced, as the node
             * is not in the tree between sites 5 and 6. It costs less than
             * a switch at the sites before, so the breakpoint can only be
             * there. */
            first = 6;
        }
        num_before_last = 0;
        for (k = 0; k < (int) fixture_repetitions(400, 100); k++) {
            rho_value = 0.05 + 0.25 * rng_uniform(&rng);
            mu_value = 1e-4 + 9.9e-3 * rng_uniform(&rng);
            constant_rates(RANGE_NUM_SITES, rho_value, mu_value, rho_values, mu_values);
            /* The ranges of every HMM are checked against the reference */
            check_viterbi(&fixture, &params, h);
            run_viterbi(&fixture.viterbi[VITERBI_DEFAULT], &params, 0, RANGE_NUM_SITES,
                h, &result);
            CU_ASSERT_EQUAL_FATAL(result.path_length, 2);
            CU_ASSERT_EQUAL(result.parent[0], 2);
            CU_ASSERT_EQUAL(result.parent[1], 1);
            CU_ASSERT_EQUAL(result.left_min[0], first);
            CU_ASSERT_EQUAL(result.left_max[0], examples[j].last);
            CU_ASSERT_EQUAL(result.left_min[1], 0);
            CU_ASSERT_EQUAL(result.left_max[1], 0);
            if (result.left[0] < result.left_max[0]) {
                CU_ASSERT_EQUAL(result.left[0], 6);
                num_before_last++;
            }
        }
        CU_ASSERT_EQUAL(num_before_last > 0, rounding);
        fixture_free(&fixture);
    }

    /* A window that the path leaves no room in: the breakpoint is at the
     * only site it can be at */
    build_range_ts(&fixture.ts, 2, one_tree);
    fixture_init(&fixture);
    constant_rates(RANGE_NUM_SITES, 0.2, 1e-3, rho_values, mu_values);
    run_viterbi(&fixture.viterbi[VITERBI_DEFAULT], &params, 2, 10, h, &result);
    CU_ASSERT_EQUAL_FATAL(result.path_length, 2);
    CU_ASSERT_EQUAL(result.left_min[0], 3);
    CU_ASSERT_EQUAL(result.left_max[0], 9);
    CU_ASSERT_EQUAL(result.left_min[1], 2);
    CU_ASSERT_EQUAL(result.left_max[1], 2);
    check_viterbi_window(&fixture, &params, 2, 10, h, CHECK_EXACT);
    fixture_free(&fixture);
}

/* One tree, R -> a -> x -> (w, y), with mutations that give and take away
 * the values of the nodes on the path, so that the cached walks up the tree
 * pass through nodes that have lost their values and nodes are given values
 * again while walks through them are cached. */
static void
test_walk_caches(void)
{
    enum { W, Y, X, A, R };
    const double time[] = { 0, 0, 1, 2, 3 };
    const edge_spec_t edges[] = {
        { 0, 10, R, A },
        { 0, 10, A, X },
        { 0, 10, X, W },
        { 0, 10, X, Y },
    };
    const double position[] = { 1, 2, 3, 4, 5 };
    const mutation_spec_t mutations[] = {
        { 0, A, "C" },
        { 0, W, "T" },
        { 1, Y, "C" },
        { 2, W, "G" },
        { 3, X, "T" },
        { 3, A, "G" },
        { 4, Y, "T" },
        { 4, X, "C" },
    };
    fixture_t fixture;

    build_ts(&fixture.ts, 10, 5, time, 4, edges, 5, position,
        sizeof(mutations) / sizeof(*mutations), mutations);
    fixture_init(&fixture);
    check_fixture(&fixture, 2);
    fixture_free(&fixture);
}

/* One tree, R -> (a, l0, ..., l19) and a -> (u, d), and an isolated node
 * z, with the specified mutations. */
#define SPARSE_NUM_LEAVES 20
enum {
    SPARSE_U = SPARSE_NUM_LEAVES,
    SPARSE_D,
    SPARSE_Z,
    SPARSE_A,
    SPARSE_R,
    SPARSE_NUM_NODES
};

static void
build_sparse_ts(tsk_treeseq_t *ts, tsk_size_t num_sites, tsk_size_t num_mutations,
    const mutation_spec_t *mutations)
{
    double time[SPARSE_NUM_NODES];
    edge_spec_t edges[SPARSE_NUM_LEAVES + 3];
    double position[MAX_TEST_SITES];
    tsk_size_t j;

    for (j = 0; j < SPARSE_NUM_NODES; j++) {
        time[j] = j == SPARSE_R ? 2 : (j == SPARSE_A ? 1 : 0);
    }
    for (j = 0; j < SPARSE_NUM_LEAVES + 3; j++) {
        edges[j].left = 0;
        edges[j].right = 10;
        edges[j].parent = SPARSE_R;
        edges[j].child = (tsk_id_t) j;
    }
    edges[SPARSE_U].parent = SPARSE_A;
    edges[SPARSE_D].parent = SPARSE_A;
    edges[SPARSE_NUM_LEAVES + 2].child = SPARSE_A;
    for (j = 0; j < num_sites; j++) {
        position[j] = (double) j + 0.5;
    }
    build_ts(ts, 10, SPARSE_NUM_NODES, time, SPARSE_NUM_LEAVES + 3, edges, num_sites,
        position, num_mutations, mutations);
}

static void
check_sparse_script(tsk_size_t num_sites, tsk_size_t num_mutations,
    const mutation_spec_t *mutations, uint64_t seed)
{
    fixture_t fixture;

    build_sparse_ts(&fixture.ts, num_sites, num_mutations, mutations);
    fixture_init(&fixture);
    check_fixture(&fixture, seed);
    /* Sites are processed sparsely when every tree is numbered */
    CU_ASSERT(fixture.num_sparse_sites[VITERBI_SPARSE] > 0);
    CU_ASSERT_EQUAL(fixture.num_sparse_sites[VITERBI_DEFAULT], 0);
    fixture_free(&fixture);
}

/* Sites of a numbered tree at which only the nodes that mismatch are
 * processed: the cases of the mutations at a site, and of the nodes that
 * are too costly to matter at the next site. */
static void
test_sparse_sites(void)
{
    mutation_spec_t many[SPARSE_NUM_LEAVES + 3];
    /* Mutations on a node and below it at later sites */
    const mutation_spec_t nested_sites[] = {
        { 0, SPARSE_A, "C" },
        { 1, SPARSE_D, "C" },
        { 2, SPARSE_U, "G" },
        { 4, SPARSE_A, "C" },
        { 5, SPARSE_A, "C" },
    };
    /* Several mutations on a node, mutations below mutations, back to the
     * ancestral state and to the state inherited, and on a node that is
     * not in the tree */
    const mutation_spec_t nested_mutations[] = {
        { 1, SPARSE_A, "C" },
        { 1, SPARSE_A, "G" },
        { 1, SPARSE_D, "G" },
        { 1, SPARSE_U, "A" },
        { 1, SPARSE_Z, "C" },
        { 2, SPARSE_A, "T" },
        { 2, SPARSE_U, "T" },
        { 2, SPARSE_D, "A" },
        { 2, 0, "C" },
        { 2, 0, "A" },
        { 2, 19, "G" },
        { 3, SPARSE_R, "C" },
        { 3, SPARSE_A, "A" },
        { 3, SPARSE_U, "C" },
        { 3, 7, "T" },
    };
    const mutation_spec_t back[] = {
        { 0, SPARSE_A, "C" },
        { 0, SPARSE_U, "A" },
        { 1, SPARSE_U, "C" },
    };
    tsk_size_t j;

    /* A site with a mutation on every leaf, after which there are enough
     * nodes with values to remove the ones that aren't needed in one pass */
    many[0].site = 0;
    many[0].node = SPARSE_U;
    many[0].derived_state = "C";
    many[1].site = 1;
    many[1].node = SPARSE_A;
    many[1].derived_state = "C";
    for (j = 0; j < SPARSE_NUM_LEAVES; j++) {
        many[j + 2].site = 2;
        many[j + 2].node = (tsk_id_t) j;
        many[j + 2].derived_state = "C";
    }
    many[SPARSE_NUM_LEAVES + 2].site = 3;
    many[SPARSE_NUM_LEAVES + 2].node = SPARSE_D;
    many[SPARSE_NUM_LEAVES + 2].derived_state = "C";
    check_sparse_script(5, SPARSE_NUM_LEAVES + 3, many, 3);
    check_sparse_script(
        7, sizeof(nested_sites) / sizeof(*nested_sites), nested_sites, 4);
    check_sparse_script(
        5, sizeof(nested_mutations) / sizeof(*nested_mutations), nested_mutations, 5);
    check_sparse_script(4, sizeof(back) / sizeof(*back), back, 6);
}

/* One tree, R -> a -> (K leaves), with a mutation on every leaf at the
 * first site and on a at the second, and a third site. */
static void
build_star_ts(tsk_treeseq_t *ts, tsk_size_t num_leaves)
{
    const tsk_size_t num_nodes = num_leaves + 2;
    const tsk_id_t a = (tsk_id_t) num_leaves;
    const tsk_id_t root = a + 1;
    const double position[] = { 1, 2, 3 };
    double *time = test_malloc(num_nodes * sizeof(double));
    edge_spec_t *edges = test_malloc((num_leaves + 1) * sizeof(edge_spec_t));
    mutation_spec_t *mutations = test_malloc((num_leaves + 1) * sizeof(mutation_spec_t));
    tsk_size_t j;

    for (j = 0; j < num_leaves; j++) {
        time[j] = 0;
        edges[j].left = 0;
        edges[j].right = 10;
        edges[j].parent = a;
        edges[j].child = (tsk_id_t) j;
        mutations[j].site = 0;
        mutations[j].node = (tsk_id_t) j;
        mutations[j].derived_state = "C";
    }
    time[a] = 1;
    time[root] = 2;
    edges[num_leaves].left = 0;
    edges[num_leaves].right = 10;
    edges[num_leaves].parent = root;
    edges[num_leaves].child = a;
    mutations[num_leaves].site = 1;
    mutations[num_leaves].node = a;
    mutations[num_leaves].derived_state = "G";
    build_ts(ts, 10, num_nodes, time, num_leaves + 1, edges, 3, position, num_leaves + 1,
        mutations);
    free(time);
    free(edges);
    free(mutations);
}

/* Numbered trees with more nodes than there are bits in a word of the set
 * of nodes with values: 64 nodes, and more. */
static void
test_sparse_many_nodes(void)
{
    const tsk_size_t num_leaves[] = { 62, 70, 150 };
    fixture_t fixture;
    size_t j;

    for (j = 0; j < sizeof(num_leaves) / sizeof(*num_leaves); j++) {
        build_star_ts(&fixture.ts, num_leaves[j]);
        fixture_init(&fixture);
        check_fixture(&fixture, 7 + j);
        CU_ASSERT(fixture.num_sparse_sites[VITERBI_SPARSE] > 0);
        fixture_free(&fixture);
    }
}

/* The values of a site must fit in a block of the matrix. */
static void
test_matrix_block_too_small(void)
{
    int ret;
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_viterbi_t viterbi;
    tsls_forward_t forward;
    tsls_backward_t backward;
    tsls_compressed_matrix_t matrix;
    params_t params = { rho, mu, 0, 0, false };
    tsls_allele_t h[] = { 0, 0, 0 };
    double norm[] = { 1, 1, 1 };
    viterbi_result_t result;

    /* The 130 leaves and the root have values at the first site, which
     * take 131 * 8 bytes */
    build_star_ts(&ts, 130);
    ret = index_init_acgt(&index, &ts);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_viterbi_alloc(
        &viterbi, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_forward_alloc(
        &forward, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_backward_alloc(
        &backward, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_compressed_matrix_alloc(&matrix, 3, 1024);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = viterbi_run(&viterbi, &params, 0, 3, h, result.match, &result.path_length,
        result.left, result.right, result.parent, result.left_min, result.left_max,
        &matrix);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_NO_MEMORY);
    ret = forward_run(&forward, &params, h, &matrix);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_NO_MEMORY);
    ret = backward_run(&backward, &params, h, norm, &matrix);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_NO_MEMORY);
    tsls_compressed_matrix_free(&matrix);

    /* They fit in a larger block */
    ret = tsls_compressed_matrix_alloc(&matrix, 3, 2048);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = forward_run(&forward, &params, h, &matrix);
    CU_ASSERT_EQUAL(ret, 0);
    CU_ASSERT_EQUAL(matrix.num_values[0], 131);
    tsls_compressed_matrix_free(&matrix);

    tsls_viterbi_free(&viterbi);
    tsls_forward_free(&forward);
    tsls_backward_free(&backward);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

static void
test_windows(void)
{
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    tsls_allele_t h[MAX_TEST_SITES];
    fixture_t fixture;
    uint64_t rng = 11;
    tsk_id_t start, end, m;
    int j;

    build_wf_ts(&fixture.ts, 7, 12);
    fixture_init(&fixture);
    m = (tsk_id_t) fixture.num_sites;
    for (j = 0; j < 2; j++) {
        make_query(&fixture, &rng, h);
        if (j == 0) {
            constant_rates(fixture.num_sites, 0.02, 0.01, rho_values, mu_values);
        } else {
            random_rates(&rng, fixture.num_sites, rho_values, mu_values);
        }
        for (start = 0; start < m; start += 5) {
            for (end = start + 1; end <= m; end += 6) {
                check_viterbi_window(&fixture, &params, start, end, h, CHECK_EXACT);
            }
            check_viterbi_window(&fixture, &params, start, m, h, CHECK_EXACT);
        }
        check_viterbi_window(&fixture, &params, m - 1, m, h, CHECK_EXACT);
    }
    fixture_free(&fixture);
}

static void
test_missing_data(void)
{
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    tsls_allele_t h[MAX_TEST_SITES];
    const double num_trees_hint[] = { 0, 6 };
    viterbi_result_t result;
    fixture_t fixture;
    uint64_t rng = 13;
    tsk_size_t j, m;
    size_t k;

    for (k = 0; k < sizeof(num_trees_hint) / sizeof(*num_trees_hint); k++) {
        build_wf_ts(&fixture.ts, 8, num_trees_hint[k]);
        fixture_init(&fixture);
        m = fixture.num_sites;
        constant_rates(m, 0.02, 0.01, rho_values, mu_values);

        /* With no data every node is as good as any other, so one that is
         * in every tree is copied throughout */
        for (j = 0; j < m; j++) {
            h[j] = TSLS_MISSING_DATA;
        }
        check_all(&fixture, &params, h);
        run_viterbi(
            &fixture.viterbi[VITERBI_DEFAULT], &params, 0, (tsk_id_t) m, h, &result);
        CU_ASSERT_EQUAL(result.path_length, 1);

        /* Missing at the ends, in the middle, and at alternate sites */
        make_query(&fixture, &rng, h);
        for (j = 0; j < 10; j++) {
            h[j] = TSLS_MISSING_DATA;
            h[m - 1 - j] = TSLS_MISSING_DATA;
        }
        check_all(&fixture, &params, h);
        make_query(&fixture, &rng, h);
        for (j = 15; j < 35; j++) {
            h[j] = TSLS_MISSING_DATA;
        }
        check_all(&fixture, &params, h);
        make_query(&fixture, &rng, h);
        for (j = 0; j < m; j += 2) {
            h[j] = TSLS_MISSING_DATA;
        }
        check_all(&fixture, &params, h);
        CU_ASSERT(fixture.num_sparse_sites[VITERBI_SPARSE] > 0);
        fixture_free(&fixture);
    }
}

/* The allele probabilities for haplotypes that are mostly
 * missing, as when imputing: the sites with no allele are not passes over
 * the nodes. */
static void
test_allele_probabilities(void)
{
    int ret;
    const double num_trees_hint[] = { 0, 6, 30 };
    const double missing[] = { 0.5, 0.9, 1 };
    const double extreme[][2]
        = { { 0.9, 0.2 }, { 1e-8, 1e-8 }, { 1, 0.01 }, { 0, 0.01 } };
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    tsls_allele_t h[MAX_TEST_SITES];
    double Q[MAX_TEST_SITES * REFERENCE_NUM_ALLELES];
    double other_Q[MAX_TEST_SITES * REFERENCE_NUM_ALLELES];
    double norm[MAX_TEST_SITES];
    double other_norm[MAX_TEST_SITES];
    fixture_t fixture;
    tsls_allele_probabilities_t *allele_probabilities = &fixture.allele_probabilities;
    tsls_allele_probabilities_t other;
    uint64_t rng;
    uint64_t seed;
    size_t j, k, x;
    tsk_size_t m, site;

    for (seed = 1; seed <= fixture_repetitions(3, 1); seed++) {
        for (j = 0; j < sizeof(num_trees_hint) / sizeof(*num_trees_hint); j++) {
            build_wf_ts(&fixture.ts, seed, num_trees_hint[j]);
            fixture_init(&fixture);
            m = fixture.num_sites;
            rng = seed + 100 * j;
            for (k = 0; k < sizeof(missing) / sizeof(*missing); k++) {
                make_query(&fixture, &rng, h);
                for (site = 0; site < m; site++) {
                    if (rng_uniform(&rng) < missing[k]) {
                        h[site] = TSLS_MISSING_DATA;
                    }
                }
                constant_rates(m, 0.02, 0.01, rho_values, mu_values);
                check_forward_backward(&fixture, &params, h);
                random_rates(&rng, m, rho_values, mu_values);
                check_forward_backward(&fixture, &params, h);
                /* Rates at which the scale of the values moves fast, or
                 * not at all, between the sites with alleles */
                for (x = 0; x < sizeof(extreme) / sizeof(*extreme); x++) {
                    constant_rates(
                        m, extreme[x][0], extreme[x][1], rho_values, mu_values);
                    check_forward_backward(&fixture, &params, h);
                }
            }
            fixture_free(&fixture);
        }
    }

    build_wf_ts(&fixture.ts, 4, 6);
    fixture_init(&fixture);
    m = fixture.num_sites;
    rng = 4;
    constant_rates(m, 0.02, 0.01, rho_values, mu_values);
    make_query(&fixture, &rng, h);

    /* A tsls_allele_probabilities_t borrows the index and
     * nothing else: a new one gives the same values as one that has run
     * other haplotypes */
    check_forward_backward(&fixture, &params, h);
    for (site = 0; site < m; site += 3) {
        h[site] = TSLS_MISSING_DATA;
    }
    ret = tsls_allele_probabilities_run(
        allele_probabilities, h, rho_values, mu_values, REFERENCE_NUM_ALLELES, norm, Q);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_allele_probabilities_alloc(&other, &fixture.index, fixture.model);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_allele_probabilities_run(
        &other, h, rho_values, mu_values, REFERENCE_NUM_ALLELES, other_norm, other_Q);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_EQUAL(memcmp(norm, other_norm, m * sizeof(*norm)), 0);
    CU_ASSERT_EQUAL(memcmp(Q, other_Q, m * REFERENCE_NUM_ALLELES * sizeof(*Q)), 0);
    tsls_allele_probabilities_free(&other);

    /* Fewer columns than a site has alleles */
    ret = tsls_allele_probabilities_run(allele_probabilities, h, rho_values, mu_values,
        REFERENCE_NUM_ALLELES - 1, norm, Q);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_PARAM_VALUE);
    /* An allele that the site does not have */
    h[m - 1] = REFERENCE_NUM_ALLELES;
    ret = tsls_allele_probabilities_run(
        allele_probabilities, h, rho_values, mu_values, REFERENCE_NUM_ALLELES, norm, Q);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_HAPLOTYPE_ALLELE);
    h[m - 1] = -2;
    ret = tsls_allele_probabilities_run(
        allele_probabilities, h, rho_values, mu_values, REFERENCE_NUM_ALLELES, norm, Q);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_BAD_HAPLOTYPE_ALLELE);

    /* It still works after the errors */
    h[m - 1] = TSLS_MISSING_DATA;
    check_forward_backward(&fixture, &params, h);
    fixture_free(&fixture);
}

static void
test_pruning(void)
{
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    params_t pruned;
    tsls_allele_t h[MAX_TEST_SITES];
    fixture_t fixture;
    tsls_viterbi_t *viterbi = &fixture.viterbi[VITERBI_DEFAULT];
    uint64_t rng = 17;
    /* The odds of switching to a node rather than staying: a node with
     * a value below this is beaten by a switch at the next site, so
     * pruning at this value doesn't change the best path */
    double lossless;
    double mean_num_values;
    tsk_size_t m;
    tsk_id_t end;
    int q;

    build_wf_ts(&fixture.ts, 9, 3);
    fixture_init(&fixture);
    m = fixture.num_sites;
    end = (tsk_id_t) m;
    constant_rates(m, 0.02, 0.01, rho_values, mu_values);
    lossless = (0.02 / (double) fixture.num_nodes)
               / (1 - 0.02 + 0.02 / (double) fixture.num_nodes);

    for (q = 0; q < 4; q++) {
        make_query(&fixture, &rng, h);
        check_all(&fixture, &params, h);
        check_viterbi_path(&fixture, viterbi, &params, 0, end, h, NULL);
        mean_num_values = tsls_viterbi_get_mean_num_values(viterbi);

        pruned = params;
        pruned.prune_threshold = lossless;
        check_viterbi_window(&fixture, &pruned, 0, end, h, CHECK_OPTIMAL);

        /* Strong pruning leaves fewer values */
        pruned = params;
        pruned.prune_threshold = 0.5;
        check_viterbi_window(&fixture, &pruned, 0, end, h, CHECK_VALID);
        check_viterbi_path(&fixture, viterbi, &pruned, 0, end, h, NULL);
        CU_ASSERT(tsls_viterbi_get_mean_num_values(viterbi) < mean_num_values);
    }
    fixture_free(&fixture);
}

static void
test_statistics(void)
{
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    tsls_allele_t h[MAX_TEST_SITES];
    fixture_t fixture;
    tsls_viterbi_t *sparse = &fixture.viterbi[VITERBI_DEFAULT];
    tsls_viterbi_t *dense = &fixture.viterbi[VITERBI_DENSE];
    uint64_t rng = 23;
    double m;
    int j;

    build_wf_ts(&fixture.ts, 12, 0);
    fixture_init(&fixture);
    m = (double) fixture.num_sites;
    constant_rates(fixture.num_sites, 0.02, 0.01, rho_values, mu_values);
    make_query(&fixture, &rng, h);

    /* Before the first run */
    for (j = 0; j < NUM_VITERBI; j++) {
        CU_ASSERT_EQUAL(tsls_viterbi_get_mean_traceback_size(&fixture.viterbi[j]), 0);
        CU_ASSERT_EQUAL(tsls_viterbi_get_mean_delta_size(&fixture.viterbi[j]), 0);
        CU_ASSERT_EQUAL(tsls_viterbi_get_mean_num_values(&fixture.viterbi[j]), 0);
        CU_ASSERT_EQUAL(tsls_viterbi_get_mean_num_updated(&fixture.viterbi[j]), 0);
        CU_ASSERT(tsls_viterbi_get_total_memory(&fixture.viterbi[j]) > 0);
    }

    /* The roots have values at every site. Sparse sites update fewer nodes
     * than dense sites, which update every node with a value. */
    check_viterbi_path(&fixture, sparse, &params, 0, (tsk_id_t) m, h, NULL);
    check_viterbi_path(&fixture, dense, &params, 0, (tsk_id_t) m, h, NULL);
    CU_ASSERT(sparse->num_sparse_sites > 0);
    CU_ASSERT(tsls_viterbi_get_mean_num_values(sparse) >= 1);
    CU_ASSERT(tsls_viterbi_get_mean_num_values(dense) >= 1);
    CU_ASSERT(tsls_viterbi_get_mean_num_updated(dense)
              >= tsls_viterbi_get_mean_num_values(dense));
    CU_ASSERT(tsls_viterbi_get_mean_num_updated(sparse)
              < tsls_viterbi_get_mean_num_updated(dense));
    CU_ASSERT_EQUAL(tsls_viterbi_get_mean_traceback_size(sparse),
        tsls_viterbi_get_mean_num_values(sparse));
    CU_ASSERT(tsls_viterbi_get_mean_delta_size(sparse) > 0);
    CU_ASSERT(tsls_viterbi_get_mean_delta_size(dense) > 0);
    CU_ASSERT_EQUAL(sparse->stats_num_sites, fixture.num_sites);
    CU_ASSERT(
        (double) sparse->stats_max_values >= tsls_viterbi_get_mean_num_values(sparse));

    /* The means are over the sites of the window */
    check_viterbi_path(&fixture, dense, &params, 10, 20, h, NULL);
    CU_ASSERT_EQUAL(dense->stats_num_sites, 10);
    CU_ASSERT_EQUAL(tsls_viterbi_get_mean_num_values(dense),
        (double) dense->stats_total_values / 10);
    fixture_free(&fixture);
}

/* The stamps that mark the nodes recorded at a site, and the nodes with
 * cached walks, start again when they reach the largest value. */
static void
test_stamp_wraparound(void)
{
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    tsls_allele_t h[MAX_TEST_SITES];
    viterbi_result_t expected, result;
    fixture_t fixture;
    tsls_viterbi_t *viterbi;
    uint64_t rng = 29;
    tsk_id_t end;
    int j;

    build_wf_ts(&fixture.ts, 14, 6);
    fixture_init(&fixture);
    end = (tsk_id_t) fixture.num_sites;
    constant_rates(fixture.num_sites, 0.02, 0.01, rho_values, mu_values);
    make_query(&fixture, &rng, h);
    for (j = 0; j < NUM_VITERBI; j++) {
        viterbi = &fixture.viterbi[j];
        run_viterbi(viterbi, &params, 0, end, h, &expected);
        CU_ASSERT(viterbi->recorder.current_stamp < UINT32_MAX / 2);
        CU_ASSERT(viterbi->state.cache_stamp < TSLS_LISTED_STAMP / 2);

        viterbi->recorder.current_stamp = UINT32_MAX - 2;
        viterbi->state.cache_stamp = TSLS_LISTED_STAMP - 1;
        run_viterbi(viterbi, &params, 0, end, h, &result);
        verify_results_equal(&result, &expected);
        CU_ASSERT(viterbi->recorder.current_stamp < UINT32_MAX / 2);
        CU_ASSERT(viterbi->state.cache_stamp < TSLS_LISTED_STAMP / 2);
    }
    /* The walks are cached in the forward and backward algorithms too */
    fixture.viterbi[VITERBI_DEFAULT].state.cache_stamp = TSLS_LISTED_STAMP - 1;
    check_all(&fixture, &params, h);
    CU_ASSERT(
        fixture.viterbi[VITERBI_DEFAULT].state.cache_stamp < TSLS_LISTED_STAMP / 2);
    fixture_free(&fixture);
}

/* The memory of the traceback is released at the start of a run if it has
 * grown too large. */
static void
test_traceback_realloc(void)
{
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    tsls_allele_t h[MAX_TEST_SITES];
    viterbi_result_t expected, result;
    fixture_t fixture;
    tsls_viterbi_t *viterbi = &fixture.viterbi[VITERBI_DEFAULT];
    uint64_t rng = 31;
    tsk_id_t end;
    size_t total_memory;
    int j;

    build_wf_ts(&fixture.ts, 15, 3);
    fixture_init(&fixture);
    end = (tsk_id_t) fixture.num_sites;
    constant_rates(fixture.num_sites, 0.02, 0.01, rho_values, mu_values);
    make_query(&fixture, &rng, h);
    run_viterbi(viterbi, &params, 0, end, h, &expected);
    total_memory = tsls_viterbi_get_total_memory(viterbi);
    CU_ASSERT(total_memory > 0);

    viterbi->traceback_realloc_size = 0;
    for (j = 0; j < 2; j++) {
        run_viterbi(viterbi, &params, 0, end, h, &result);
        verify_results_equal(&result, &expected);
        CU_ASSERT_EQUAL(tsls_viterbi_get_total_memory(viterbi), total_memory);
    }
    fixture_free(&fixture);
}

/* Run Viterbi on the haplotype of node 1 in the forest, and check the path */
static void
verify_node1_path(tsls_viterbi_t *viterbi, tsk_id_t start, tsk_id_t end)
{
    int ret;
    tsls_allele_t h[] = { 1, 1, 2, 0 };
    tsls_allele_t match[4];
    double left[4], right[4], left_min[4], left_max[4];
    tsk_id_t parent[4];
    size_t path_length;
    params_t params = { rho, mu, 0, 0, false };

    ret = viterbi_run(viterbi, &params, start, end, h, match, &path_length, left, right,
        parent, left_min, left_max, NULL);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_EQUAL(path_length, 1);
    CU_ASSERT_EQUAL(parent[0], 1);
}

static void
test_release_memory(void)
{
    int ret;
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_viterbi_t viterbi;
    size_t one_block, small_block, grown;

    build_forest_ts(&ts, false);
    ret = index_init_acgt(&index, &ts);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    ret = tsls_viterbi_alloc(
        &viterbi, &index, TSLS_MODEL_ALL_NODES, TSLS_EXTENDED_CHECKS);
    CU_ASSERT_EQUAL_FATAL(ret, 0);

    /* A new HMM can be released, and a run that fits in the first block
     * does not grow the traceback */
    one_block = tsls_viterbi_get_total_memory(&viterbi);
    ret = tsls_viterbi_release_memory(&viterbi);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_EQUAL(tsls_viterbi_get_total_memory(&viterbi), one_block);
    verify_node1_path(&viterbi, 0, 4);
    CU_ASSERT_EQUAL(tsls_viterbi_get_total_memory(&viterbi), one_block);

    /* With blocks that hold the traceback of one site, a run takes several
     * blocks, which are kept for the runs after it */
    viterbi.traceback_block_size = 4 * sizeof(tsls_traceback_entry_t);
    ret = tsls_viterbi_release_memory(&viterbi);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    small_block = tsls_viterbi_get_total_memory(&viterbi);
    CU_ASSERT(small_block < one_block);
    verify_node1_path(&viterbi, 0, 4);
    grown = tsls_viterbi_get_total_memory(&viterbi);
    CU_ASSERT(grown > small_block);
    verify_node1_path(&viterbi, 2, 4);
    CU_ASSERT_EQUAL(tsls_viterbi_get_total_memory(&viterbi), grown);

    /* Releasing goes back to one block. The traceback of the last run is
     * gone, and the HMM runs as before. */
    ret = tsls_viterbi_release_memory(&viterbi);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    CU_ASSERT_EQUAL(tsls_viterbi_get_total_memory(&viterbi), small_block);
    CU_ASSERT(tsls_viterbi_get_mean_traceback_size(&viterbi) > 0);
    tsls_viterbi_print_state(&viterbi, _devnull);
    verify_node1_path(&viterbi, 0, 4);
    CU_ASSERT_EQUAL(tsls_viterbi_get_total_memory(&viterbi), grown);

    /* A run releases the traceback first if it is over the HMM's own limit */
    viterbi.traceback_realloc_size = small_block;
    verify_node1_path(&viterbi, 2, 4);
    CU_ASSERT(tsls_viterbi_get_total_memory(&viterbi) < grown);

    tsls_viterbi_free(&viterbi);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

static void
test_viterbi_boundaries(void)
{
    fixture_t fixture;
    tsls_viterbi_t *viterbi = &fixture.viterbi[VITERBI_DEFAULT];
    tsls_compressed_matrix_t matrix;
    viterbi_result_t result;
    tsls_viterbi_options_t options
        = { .has_left_parent = true, .has_right_parent = true };
    const tsls_allele_t h[] = { -1, -1, -1, -1, -1, -1 };
    double rho[] = { 0, 0, 0, 0, 0, 0 };
    const double mu[] = { 0, 0, 0, 0, 0, 0 };
    const struct {
        tsk_id_t start, left, right;
        int error;
    } cases[] = {
        /* TR_D is a child of TR_A, but staying on A cannot reach D. */
        { 1, TR_A, TR_D, TSLS_ERR_ZERO_PATH_WEIGHT },
        { 1, TR_Z, TR_D, TSLS_ERR_BAD_BOUNDARY_PARENT },
        { 3, TR_R, TR_Z, TSLS_ERR_BAD_BOUNDARY_PARENT },
        { 0, TR_A, TR_D, TSLS_ERR_BAD_BOUNDARY_PARENT },
    };
    int ret;
    size_t j, site;
    double weight;

    build_transitions_ts(&fixture.ts);
    fixture_init(&fixture);
    fixture_matrix_alloc(&fixture, &matrix);
    for (j = 0; j < sizeof(cases) / sizeof(*cases); j++) {
        options.left_parent = cases[j].left;
        options.right_parent = cases[j].right;
        ret = tsls_viterbi_run(viterbi, h, rho, mu, &options, cases[j].start, 5,
            result.match, &result.path_length, result.left, result.right, result.parent,
            result.left_min, result.left_max, NULL);
        CU_ASSERT_EQUAL(ret, cases[j].error);
    }

    /* Enable a switch at just one boundary. The whole window copies
     * the parent at the other boundary. */
    options.left_parent = TR_A;
    options.right_parent = TR_D;
    for (j = 1; j <= 5; j += 4) {
        rho[j] = 0.1;
        ret = tsls_viterbi_run(viterbi, h, rho, mu, &options, 1, 5, result.match,
            &result.path_length, result.left, result.right, result.parent,
            result.left_min, result.left_max, &matrix);
        CU_ASSERT_EQUAL_FATAL(ret, 0);
        CU_ASSERT_EQUAL(result.path_length, 1);
        CU_ASSERT_EQUAL(result.parent[0], (j == 1 ? TR_D : TR_A));
        weight = 1;
        for (site = 1; site < 5; site++) {
            weight *= matrix.normalisation_factor[site];
        }
        CU_ASSERT(is_close(weight, rho[j] / reference_num_nodes(&fixture.reference, j)));
        rho[j] = 0;
    }

    /* The only switch from A to D is below the pruning threshold.
     * Sparse processing must fall back to dense pruning at site 3. */
    rho[3] = 0.1;
    options.prune_threshold = 0.1;
    ret = tsls_viterbi_run(&fixture.viterbi[VITERBI_SPARSE], h, rho, mu, &options, 1, 5,
        result.match, &result.path_length, result.left, result.right, result.parent,
        result.left_min, result.left_max, NULL);
    CU_ASSERT_EQUAL(ret, TSLS_ERR_ZERO_PATH_WEIGHT);
    rho[3] = 0;
    options.prune_threshold = 0;

    /* Both boundaries change trees. Only the conserving model can
     * switch from a departing node into K2 at zero rate. */
    options.left_parent = TR_T0;
    options.right_parent = TR_K2;
    rho[2] = 0.2;
    ret = tsls_viterbi_run(viterbi, h, rho, mu, &options, 2, 5, result.match,
        &result.path_length, result.left, result.right, result.parent, result.left_min,
        result.left_max, NULL);
    if (reference_forced(&fixture.reference)) {
        CU_ASSERT_EQUAL_FATAL(ret, 0);
        CU_ASSERT(result.parent[0] == TR_K || result.parent[0] == TR_X1);
    } else {
        CU_ASSERT_EQUAL(ret, TSLS_ERR_ZERO_PATH_WEIGHT);
    }
    tsls_compressed_matrix_free(&matrix);
    fixture_free(&fixture);
}

static void
test_strerror(void)
{
    int j;
    const char *msg;

    for (j = 0; j < 100; j++) {
        msg = tsls_strerror(-j);
        CU_ASSERT_FATAL(msg != NULL);
        CU_ASSERT(strlen(msg) > 0);
    }
}

static int
tsls_suite_init(void)
{
    _devnull = fopen("/dev/null", "w");
    if (_devnull == NULL) {
        return CUE_SINIT_FAILED;
    }
    return CUE_SUCCESS;
}

static int
tsls_suite_cleanup(void)
{
    if (_devnull != NULL) {
        fclose(_devnull);
    }
    return CUE_SUCCESS;
}

/* Build a tree sequence with a site with no mutations at each of the
 * positions 0 to num_sites - 1, and nodes with the specified times. */
static void
build_unit_sites_ts(tsk_treeseq_t *ts, tsk_size_t num_sites, tsk_size_t num_nodes,
    const double *time, tsk_size_t num_edges, const edge_spec_t *edges,
    tsk_size_t num_mutations, const mutation_spec_t *mutations)
{
    double position[MAX_TEST_SITES];
    tsk_size_t j;

    CU_ASSERT_FATAL(num_sites <= MAX_TEST_SITES);
    for (j = 0; j < num_sites; j++) {
        position[j] = (double) j;
    }
    build_ts(ts, (double) num_sites, num_nodes, time, num_edges, edges, num_sites,
        position, num_mutations, mutations);
}

/* When a recombination is certain, a switch costs the same as staying: zero,
 * and not a little less by rounding, which the cost of a node must never
 * be. The tree of the first sixteen sites has three nodes, a number that the
 * probability of staying is not exact for, and a node enters the tree
 * before the last site, where the costs are checked. The same holds up to
 * rounding for the largest probability below 1. */
static void
test_certain_recombination(void)
{
    const double time[] = { 1, 0, 0, 0 };
    const edge_spec_t edges[] = {
        { 0, 16, 0, 1 },
        { 16, 17, 0, 1 },
        { 0, 17, 0, 2 },
        { 16, 17, 0, 3 },
    };
    const mutation_spec_t mutations[] = { { 1, 1, "C" } };
    const double certain[] = { 1, nextafter(1, 0) };
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    tsls_allele_t h[17];
    fixture_t fixture;
    size_t j;

    build_unit_sites_ts(&fixture.ts, 17, 4, time, 4, edges, 1, mutations);
    fixture_init(&fixture);
    CU_ASSERT_EQUAL(fixture.index.num_tree_nodes[15], 3);
    CU_ASSERT_EQUAL(fixture.index.num_tree_nodes[16], 4);
    memset(h, 0, sizeof(h));
    for (j = 0; j < sizeof(certain) / sizeof(*certain); j++) {
        /* A mismatch is as likely as a match */
        constant_rates(17, 0, 0.25, rho_values, mu_values);
        rho_values[1] = certain[j];
        check_all(&fixture, &params, h);
        constant_rates(17, certain[j], 0.01, rho_values, mu_values);
        check_all(&fixture, &params, h);
    }
    fixture_free(&fixture);
}

/* A switch with a probability that is very small, but not zero, is
 * possible: the odds of staying rather than switching, n (1 - r) / r, are
 * too large for a double, and their log, the cost of the switch, is not.
 * Two stars of 32 nodes, each over one site, have no node in common, so
 * that every path switches between them. */
static void
test_small_recombination(void)
{
    enum { NUM_STAR_NODES = 32 };
    const double small[] = { 1e-307, 1e-310, 1e-300 };
    double time[2 * NUM_STAR_NODES];
    edge_spec_t edges[2 * (NUM_STAR_NODES - 1)];
    double rho_values[] = { 0, 0 };
    double mu_values[] = { 0, 0 };
    params_t params = { rho_values, mu_values, 0, 0, false };
    const tsls_allele_t h[] = { 0, 0 };
    viterbi_result_t result;
    fixture_t fixture;
    size_t j, k;
    tsk_id_t tree, root, child;

    k = 0;
    for (tree = 0; tree < 2; tree++) {
        root = tree * NUM_STAR_NODES;
        time[root] = 1;
        for (child = root + 1; child < root + NUM_STAR_NODES; child++) {
            time[child] = 0;
            edges[k].left = tree;
            edges[k].right = tree + 1;
            edges[k].parent = root;
            edges[k].child = child;
            k++;
        }
    }
    build_unit_sites_ts(&fixture.ts, 2, 2 * NUM_STAR_NODES, time, k, edges, 0, NULL);
    fixture_init(&fixture);
    CU_ASSERT_EQUAL(fixture.index.num_tree_nodes[0], NUM_STAR_NODES);
    CU_ASSERT_EQUAL(fixture.index.num_tree_nodes[1], NUM_STAR_NODES);
    for (j = 0; j < sizeof(small) / sizeof(*small); j++) {
        rho_values[1] = small[j];
        check_viterbi(&fixture, &params, h);
        if (small[j] >= DBL_MIN) {
            /* The forward and backward values are probabilities, which
             * lose their precision below the smallest normal double */
            check_forward_backward(&fixture, &params, h);
        }
        for (k = 0; k < NUM_VITERBI; k++) {
            run_viterbi(&fixture.viterbi[k], &params, 0, 2, h, &result);
            CU_ASSERT_EQUAL_FATAL(result.path_length, 2);
            CU_ASSERT_EQUAL(result.left[0], 1);
            CU_ASSERT(result.parent[0] >= NUM_STAR_NODES);
            CU_ASSERT(result.parent[1] < NUM_STAR_NODES);
        }
    }
    fixture_free(&fixture);
}

/* Two positions of a breakpoint that are as likely as each other, with
 * rates that differ between the sites: their costs are sums of different
 * terms, which are equal only up to rounding. Node 1 has the alleles of the
 * haplotype at the first two sites, and the root at the last. With 4 nodes
 * in the tree at the second site and 2 at the last, a switch at the second
 * site has the weight (0.5 / 4) / (0.5 + 0.5 / 4) = 1 / 5 beside staying,
 * with a mismatch of weight (1 / 6) / (1 / 2) = 1 / 3, and a switch at the
 * last (0.125 / 2) / (0.875 + 0.125 / 2) = 1 / 15. */
static void
test_tied_breakpoints(void)
{
    const double time[] = { 1, 0, 0, 0 };
    const edge_spec_t edges[] = { { 0, 3, 0, 1 }, { 1, 2, 0, 2 }, { 1, 2, 0, 3 } };
    const mutation_spec_t mutations[] = { { 0, 1, "C" }, { 1, 1, "C" }, { 2, 1, "C" } };
    double rho_values[] = { 0, 0.5, 0.125 };
    double mu_values[] = { 0.001, 1.0 / 6, 0.001 };
    params_t params = { rho_values, mu_values, 0, 0, false };
    const tsls_allele_t h[] = { 1, 1, 0 };
    viterbi_result_t result;
    fixture_t fixture;
    int j;

    build_unit_sites_ts(&fixture.ts, 3, 4, time, 3, edges, 3, mutations);
    fixture_init(&fixture);
    if (fixture.model == TSLS_MODEL_ALL_NODES) {
        /* A recombination chooses among 4 nodes at every site, so the
         * tie is at another rate */
        rho_values[2] = 2.0 / 9;
    } else {
        CU_ASSERT_EQUAL(fixture.index.num_tree_nodes[1], 4);
        CU_ASSERT_EQUAL(fixture.index.num_tree_nodes[2], 2);
    }
    check_viterbi(&fixture, &params, h);
    for (j = 0; j < NUM_VITERBI; j++) {
        run_viterbi(&fixture.viterbi[j], &params, 0, 3, h, &result);
        CU_ASSERT_EQUAL_FATAL(result.path_length, 2);
        CU_ASSERT_EQUAL(result.parent[0], 0);
        CU_ASSERT_EQUAL(result.parent[1], 1);
        CU_ASSERT_EQUAL(result.left_min[0], 1);
        CU_ASSERT_EQUAL(result.left_max[0], 2);
    }
    /* A switch at the last site that is more likely by a part in a million
     * is not rounding: the breakpoint is there, and cannot move */
    rho_values[2] *= 1 + 1e-6;
    check_viterbi(&fixture, &params, h);
    for (j = 0; j < NUM_VITERBI; j++) {
        run_viterbi(&fixture.viterbi[j], &params, 0, 3, h, &result);
        CU_ASSERT_EQUAL_FATAL(result.path_length, 2);
        CU_ASSERT_EQUAL(result.left[0], 2);
        CU_ASSERT_EQUAL(result.left_min[0], 2);
        CU_ASSERT_EQUAL(result.left_max[0], 2);
    }
    fixture_free(&fixture);
}

/* Tiny probabilities must survive when almost all the mass leaves
 * the tree or a very small recombination rate follows a large one. */
static void
test_allele_probabilities_precision(void)
{
    const double leaves_time[] = { 1, 0, 0, 0, 0 };
    /* Every node has allele A at the first two sites, so the haplotype
     * copies one that has. Nodes 1 and 2 enter the tree before the third
     * site and leave after it, with backward values that are 10^20 times
     * those of the others, which have all the probability. */
    const edge_spec_t backward_edges[] = {
        { 0, 1, 0, 2 },
        { 0, 1, 0, 3 },
        { 1, 2, 0, 4 },
        { 2, 3, 0, 1 },
        { 2, 3, 0, 2 },
        { 2, 3, 0, 4 },
        { 3, 4, 0, 2 },
    };
    const mutation_spec_t backward_mutations[] = { { 2, 4, "C" }, { 3, 2, "C" } };
    const tsls_allele_t backward_h[] = { 0, TSLS_MISSING_DATA, 0, 1 };
    /* Nodes 1 and 2 have the allele of the haplotype at the first site and
     * leave the tree after it, and nodes 0, 3 and 4 do not. With no
     * recombination, the forward values at the second site are those of
     * nodes 0, 3 and 4, which are mu of those of the others. */
    const edge_spec_t forward_edges[] = {
        { 0, 1, 0, 1 },
        { 0, 1, 0, 2 },
        { 0, 3, 0, 3 },
        { 0, 3, 0, 4 },
    };
    const mutation_spec_t forward_mutations[] = {
        { 0, 0, "C" },
        { 0, 1, "A" },
        { 0, 2, "A" },
    };
    const tsls_allele_t forward_h[] = { 0, TSLS_MISSING_DATA, 1 };
    /* Node 2 enters the tree before the second site, and its forward value
     * is what recombination gives it there and at the third site: as little
     * as a part in 10^30 of the values of nodes 0 and 1, which leave the
     * tree before the last site. Node 3 is the root there. */
    const double frame_time[] = { 1, 0, 0, 1 };
    const edge_spec_t frame_edges[] = { { 0, 3, 0, 1 }, { 1, 3, 0, 2 }, { 3, 4, 3, 2 } };
    const tsls_allele_t frame_h[]
        = { TSLS_MISSING_DATA, TSLS_MISSING_DATA, TSLS_MISSING_DATA, TSLS_MISSING_DATA };
    const double small[] = { 1e-30, 1e-18, 1e-12 };
    const double mismatch[] = { 1e-20, 1e-12, 1e-6 };
    double rho_values[MAX_TEST_SITES], mu_values[MAX_TEST_SITES];
    params_t params = { rho_values, mu_values, 0, 0, false };
    fixture_t fixture;
    size_t j;

    build_unit_sites_ts(
        &fixture.ts, 4, 5, leaves_time, 7, backward_edges, 2, backward_mutations);
    fixture_init(&fixture);
    constant_rates(4, 0, 1e-20, rho_values, mu_values);
    check_forward_backward(&fixture, &params, backward_h);
    fixture_free(&fixture);

    build_unit_sites_ts(
        &fixture.ts, 3, 5, leaves_time, 4, forward_edges, 3, forward_mutations);
    fixture_init(&fixture);
    for (j = 0; j < sizeof(mismatch) / sizeof(*mismatch); j++) {
        constant_rates(3, 0, mismatch[j], rho_values, mu_values);
        check_forward_backward(&fixture, &params, forward_h);
    }
    fixture_free(&fixture);

    build_unit_sites_ts(&fixture.ts, 4, 4, frame_time, 3, frame_edges, 0, NULL);
    fixture_init(&fixture);
    for (j = 0; j < sizeof(small) / sizeof(*small); j++) {
        constant_rates(4, small[j], 0.01, rho_values, mu_values);
        rho_values[0] = 0.3;
        rho_values[3] = 0;
        check_forward_backward(&fixture, &params, frame_h);
    }
    fixture_free(&fixture);
}

/* A small dense reference for the diploid algorithm. Keep the joint
 * weight of every ordered pair of donors for each phase history, including
 * its mixture weight. Only a merge needs the two marginals. */
enum { DIPLOID_N = 6, DIPLOID_M = 17, DIPLOID_TEST_RANK = 32 };
typedef struct {
    double p[DIPLOID_N][DIPLOID_N];
} pair_matrix_t;

typedef struct {
    int count;
    bool anchored;
    pair_matrix_t history[DIPLOID_TEST_RANK];
} pair_distribution_t;

/* Apply the transition of each homolog independently, reversing the
 * source and destination of both when moving towards the first site. */
static void
pair_move(const reference_t *ref, tsk_size_t j, double rho, bool forward,
    pair_distribution_t *d)
{
    const tsk_size_t N = ref->num_nodes;
    double n = reference_num_nodes(ref, j);
    pair_matrix_t transition = { 0 };
    tsk_size_t u, v, x, y;
    double p;
    int h;

    for (u = 0; u < N; u++) {
        for (v = 0; v < N; v++) {
            if (ref->present[(j - 1) * N + u] && ref->present[j * N + v]) {
                p = rho / n;
                if (ref->continuous[j * N + u]) {
                    p += u == v ? 1 - rho : 0;
                } else if (reference_forced(ref)) {
                    p = 1 / n;
                }
                transition.p[forward ? u : v][forward ? v : u] = p;
            }
        }
    }
    for (h = 0; h < d->count; h++) {
        pair_matrix_t next = { 0 };
        for (u = 0; u < N; u++) {
            for (v = 0; v < N; v++) {
                for (x = 0; x < N; x++) {
                    for (y = 0; y < N; y++) {
                        next.p[x][y] += d->history[h].p[u][v] * transition.p[u][x]
                                        * transition.p[v][y];
                    }
                }
            }
        }
        d->history[h] = next;
    }
}

static void
pair_merge(pair_matrix_t *joint, tsk_size_t N)
{
    double row[DIPLOID_N] = { 0 }, column[DIPLOID_N] = { 0 }, mass = 0;
    tsk_size_t u, v;

    for (u = 0; u < N; u++) {
        for (v = 0; v < N; v++) {
            row[u] += joint->p[u][v];
            column[v] += joint->p[u][v];
            mass += joint->p[u][v];
        }
    }
    if (mass > 0) {
        for (u = 0; u < N; u++) {
            for (v = 0; v < N; v++) {
                joint->p[u][v] = row[u] * column[v] / mass;
            }
        }
    }
}

/* At a heterozygote, place the two orientations in separate histories.
 * At the first anchor both labels contribute to the same history. Once
 * full, pool adjacent histories before replacing each pooled matrix by
 * the independent distribution with the same marginals. */
static double
pair_observe(const reference_t *ref, tsk_size_t j, tsls_allele_t g, double mu, int rank,
    pair_distribution_t *d)
{
    const tsk_size_t N = ref->num_nodes;
    const tsls_allele_t *allele = ref->allele + j * N;
    pair_distribution_t next = { 0 };
    int count = d->count * (g == 1 && d->anchored ? 2 : 1);
    int h, k, swapped;
    tsk_size_t u, v;
    double total = 0, p, a, b;

    next.anchored = d->anchored || g == 1;
    next.count = TSK_MIN(rank, count);
    for (h = 0; h < d->count; h++) {
        for (swapped = 0; swapped <= (g == 1); swapped++) {
            k = h + (d->anchored && swapped ? d->count : 0);
            if (count > rank) {
                k /= 2;
            }
            for (u = 0; u < N; u++) {
                a = g == TSLS_MISSING_DATA || allele[u] == (g == 2) ? 1 - mu : mu;
                for (v = 0; v < N; v++) {
                    b = g == TSLS_MISSING_DATA || allele[v] == (g > 0) ? 1 - mu : mu;
                    p = d->history[h].p[swapped ? v : u][swapped ? u : v] * a * b;
                    next.history[k].p[u][v] += p;
                    total += p;
                }
            }
        }
    }
    CU_ASSERT(total > 0);
    for (h = 0; h < next.count; h++) {
        if (count > rank) {
            pair_merge(&next.history[h], N);
        }
        for (u = 0; u < N; u++) {
            for (v = 0; v < N; v++) {
                next.history[h].p[u][v] /= total;
            }
        }
    }
    *d = next;
    return total;
}

static pair_matrix_t
pair_sum(const pair_distribution_t *d, tsk_size_t N)
{
    pair_matrix_t sum = { 0 };
    tsk_size_t u, v;
    int h;

    for (h = 0; h < d->count; h++) {
        for (u = 0; u < N; u++) {
            for (v = 0; v < N; v++) {
                sum.p[u][v] += d->history[h].p[u][v];
            }
        }
    }
    return sum;
}

/* Compare every output, storing all prefix matrices so the reference has
 * no checkpoint schedule or dependence on the order of the edge changes. */
static void
check_diploid(tsls_diploid_t *d, const reference_t *ref, const params_t *params,
    const tsls_allele_t *g, int rank)
{
    const tsk_size_t N = ref->num_nodes, m = ref->num_sites;
    const double *rho = params->recombination_probability,
                 *mu = params->mismatch_probability;
    pair_matrix_t F[DIPLOID_M], B;
    pair_distribution_t f = { .count = 1 }, b = { .count = 1 };
    double norm[DIPLOID_M], gp[3 * DIPLOID_M], same[DIPLOID_M];
    double initial = reference_start_weight(ref, params, 0), c, aligned, total, p;
    tsk_size_t j, u, v;
    int a, ret;

    CU_ASSERT_FATAL(N <= DIPLOID_N && m > 0 && m <= DIPLOID_M);
    CU_ASSERT_FATAL(rank <= DIPLOID_TEST_RANK);
    ret = tsls_diploid_run(d, g, rho, mu, rank, norm, gp, same);
    CU_ASSERT_EQUAL_FATAL(ret, 0);
    for (u = 0; u < N; u++) {
        for (v = 0; v < N; v++) {
            if (ref->present[u] && ref->present[v]) {
                f.history[0].p[u][v] = initial * initial;
            }
            b.history[0].p[u][v]
                = ref->present[(m - 1) * N + u] && ref->present[(m - 1) * N + v];
        }
    }
    for (j = 0; j < m; j++) {
        if (j > 0) {
            pair_move(ref, j, rho[j], true, &f);
        }
        c = pair_observe(ref, j, g[j], mu[j], rank, &f);
        CU_ASSERT_DOUBLE_EQUAL(norm[j], c, 1e-10 * c);
        F[j] = pair_sum(&f, N);
    }
    for (j = m; j-- > 0;) {
        double mass[3] = { 0 };
        B = pair_sum(&b, N);
        aligned = total = 0;
        for (u = 0; u < N; u++) {
            for (v = 0; v < N; v++) {
                aligned += F[j].p[u][v] * B.p[u][v];
                p = F[j].p[u][v] * (B.p[u][v] + B.p[v][u]);
                mass[ref->allele[j * N + u] + ref->allele[j * N + v]] += p;
                total += p;
            }
        }
        CU_ASSERT_FATAL(total > 0);
        for (a = 0; a < 3; a++) {
            p = g[j] == TSLS_MISSING_DATA ? mass[a] / total : (double) (g[j] == a);
            CU_ASSERT_DOUBLE_EQUAL(gp[3 * j + (size_t) a], p, 1e-10);
        }
        p = g[j] == 1 && b.anchored ? aligned / total : 0;
        CU_ASSERT_DOUBLE_EQUAL(same[j], p, 1e-10);
        if (j > 0) {
            pair_observe(ref, j, g[j], mu[j], rank, &b);
            pair_move(ref, j, rho[j], false, &b);
        }
    }
}

/* Each of four leaves can switch between two roots or leave the tree.
 * At least one edge remains. The root mutation and its reversal also
 * check the inheritance of alleles when the parent links change. */
static void
test_diploid_against_reference(void)
{
    const double time[] = { 0, 0, 0, 0, 1, 1 };
    edge_spec_t edges[4 * DIPLOID_M];
    mutation_spec_t mutations[3 * DIPLOID_M];
    tsls_allele_t g[DIPLOID_M];
    double rho[DIPLOID_M], mu[DIPLOID_M];
    params_t params = { rho, mu, 0, 0, false };
    tsk_treeseq_t ts;
    tsls_index_t index;
    reference_t ref;
    tsls_diploid_t d;
    uint64_t seed, rng;
    tsk_id_t j, u, p;
    tsk_size_t ne, nm;
    int rank;

    for (seed = 1; seed <= fixture_repetitions(5, 3); seed++) {
        rng = seed;
        ne = nm = 0;
        for (j = 0; j < DIPLOID_M; j++) {
            for (u = 0; u < 4; u++) {
                p = 4 + (tsk_id_t) rng_below(&rng, u == 0 ? 2 : 3);
                if (p < 6) {
                    edges[ne++] = (edge_spec_t) { j, j + 1, p, u };
                }
            }
            mutations[nm++] = (mutation_spec_t) { j, 4, "C" };
            mutations[nm++] = (mutation_spec_t) { j, 0, "A" };
            mutations[nm++] = (mutation_spec_t) { j, 2, "C" };
        }
        build_unit_sites_ts(&ts, DIPLOID_M, DIPLOID_N, time, ne, edges, nm, mutations);
        reference_init(&ref, &ts, fixture_model);
        CU_ASSERT_EQUAL_FATAL(tsls_index_init(&index, &ts, NULL, NULL), 0);
        CU_ASSERT_EQUAL_FATAL(tsls_diploid_alloc(&d, &index, fixture_model), 0);
        random_rates(&rng, DIPLOID_M, rho, mu);
        for (j = 0; j < DIPLOID_M; j++) {
            /* Nine anchors force repeated merges in both directions. */
            g[j] = j % 2 == 0 ? 1 : (tsls_allele_t) ((int) rng_below(&rng, 4) - 1);
        }
        for (rank = 1; rank <= DIPLOID_TEST_RANK; rank *= 2) {
            check_diploid(&d, &ref, &params, g, rank);
            CU_ASSERT_EQUAL(d.width, 2 * rank);
        }
        constant_rates(DIPLOID_M, 1, 0.5, rho, mu);
        check_diploid(&d, &ref, &params, g, 4);
        memset(g, TSLS_MISSING_DATA, sizeof(g));
        check_diploid(&d, &ref, &params, g, DIPLOID_TEST_RANK);
        CU_ASSERT_EQUAL(d.width, 2);
        tsls_diploid_free(&d);
        tsls_index_free(&index);
        reference_free(&ref);
        tsk_treeseq_free(&ts);
    }
}

/* Between sites 0 and 1 the entire tree disappears, a different tree
 * enters and leaves, and the original donors return. In the conserving
 * model only the original donors have mass to redistribute. */
static void
test_diploid_transitions(void)
{
    const double time[] = { 0, 0, 1, 0, 0, 1 };
    const edge_spec_t edges[] = { { 0, 1, 2, 0 }, { 0, 1, 2, 1 }, { 1, 2, 5, 3 },
        { 1, 2, 5, 4 }, { 2, 4, 2, 0 }, { 2, 4, 2, 1 }, { 4, 6, 5, 3 }, { 4, 6, 5, 4 } };
    const double position[] = { 0, 2, 3, 4, 5 };
    const mutation_spec_t mutations[]
        = { { 0, 0, "C" }, { 1, 0, "C" }, { 2, 0, "C" }, { 3, 3, "C" }, { 4, 3, "C" } };
    tsls_allele_t g[] = { 2, -1, 1, -1, 1 };
    double rho[] = { 0.3, 0.2, 0.1, 0.4, 0 }, mu[] = { 1, 0, 0, 0.1, 0 };
    params_t params = { rho, mu, 0, 0, false };
    double norm[5], gp[15], same[5];
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_diploid_t d;
    reference_t ref;

    build_ts(&ts, 6, 6, time, 8, edges, 5, position, 5, mutations);
    reference_init(&ref, &ts, fixture_model);
    CU_ASSERT_EQUAL_FATAL(tsls_index_init(&index, &ts, NULL, NULL), 0);
    CU_ASSERT_EQUAL_FATAL(tsls_diploid_alloc(&d, &index, fixture_model), 0);
    check_diploid(&d, &ref, &params, g, 4);
    rho[1] = 0;
    if (reference_forced(&ref)) {
        check_diploid(&d, &ref, &params, g, 2);
    } else {
        CU_ASSERT_EQUAL(tsls_diploid_run(&d, g, rho, mu, 2, norm, gp, same),
            TSLS_ERR_MATCH_IMPOSSIBLE);
    }
    rho[1] = 1e-12;
    check_diploid(&d, &ref, &params, g, 2);
    tsls_diploid_free(&d);
    tsls_index_free(&index);
    reference_free(&ref);
    tsk_treeseq_free(&ts);
}

static void
test_diploid_inputs(void)
{
    const double time[] = { 0, 0, 1 };
    const edge_spec_t edges[] = { { 0, 1, 2, 0 }, { 0, 1, 2, 1 } };
    const double bad[] = { -0.01, 1.01, NAN, INFINITY };
    tsls_allele_t g[] = { TSLS_MISSING_DATA, TSLS_MISSING_DATA };
    double norm[2], gp[6], same[2], rho[] = { 0, 0 }, mu[] = { 0, 0 };
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_diploid_t d;
    size_t i;

    build_plain_forest_ts(&ts, 0, true);
    CU_ASSERT_EQUAL_FATAL(tsls_index_init(&index, &ts, NULL, NULL), 0);
    CU_ASSERT_EQUAL(
        tsls_diploid_alloc(&d, &index, fixture_model), TSLS_ERR_BAD_PARAM_VALUE);
    tsls_diploid_free(&d);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);

    build_plain_forest_ts(&ts, 0, false);
    CU_ASSERT_EQUAL_FATAL(tsls_index_init(&index, &ts, NULL, NULL), 0);
    CU_ASSERT_EQUAL_FATAL(tsls_diploid_alloc(&d, &index, fixture_model), 0);
    CU_ASSERT_EQUAL(tsls_diploid_run(&d, NULL, NULL, NULL, 4, NULL, NULL, NULL), 0);
    tsls_diploid_free(&d);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);

    build_unit_sites_ts(&ts, 1, 3, time, 2, edges, 0, NULL);
    CU_ASSERT_EQUAL_FATAL(tsls_index_init(&index, &ts, NULL, NULL), 0);
    CU_ASSERT_EQUAL_FATAL(tsls_diploid_alloc(&d, &index, fixture_model), 0);
    for (i = 0; i < sizeof(bad) / sizeof(*bad); i++) {
        CU_ASSERT_EQUAL(tsls_diploid_run(&d, g, &bad[i], mu, 4, norm, gp, same),
            TSLS_ERR_BAD_PARAM_VALUE);
        CU_ASSERT_EQUAL(tsls_diploid_run(&d, g, rho, &bad[i], 4, norm, gp, same),
            TSLS_ERR_BAD_PARAM_VALUE);
    }
    g[0] = -2;
    CU_ASSERT_EQUAL(
        tsls_diploid_run(&d, g, rho, mu, 4, norm, gp, same), TSLS_ERR_BAD_PARAM_VALUE);
    g[0] = TSLS_MISSING_DATA;
    mu[0] = 1;
    CU_ASSERT_EQUAL(
        tsls_diploid_run(&d, g, rho, mu, 4, norm, gp, same), TSLS_ERR_MATCH_IMPOSSIBLE);
    mu[0] = 0.25;
    CU_ASSERT_EQUAL_FATAL(tsls_diploid_run(&d, g, rho, mu, 4, norm, gp, same), 0);
    CU_ASSERT_DOUBLE_EQUAL(norm[0], 0.75 * 0.75, 1e-14);
    CU_ASSERT_DOUBLE_EQUAL(gp[0], 1, 1e-14);
    CU_ASSERT_DOUBLE_EQUAL(same[0], 0, 1e-14);
    tsls_diploid_free(&d);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);

    /* With a second site in an empty tree, even a missing call fails. */
    build_unit_sites_ts(&ts, 2, 3, time, 2, edges, 0, NULL);
    CU_ASSERT_EQUAL_FATAL(tsls_index_init(&index, &ts, NULL, NULL), 0);
    CU_ASSERT_EQUAL_FATAL(tsls_diploid_alloc(&d, &index, fixture_model), 0);
    CU_ASSERT_EQUAL(
        tsls_diploid_run(&d, g, rho, mu, 4, norm, gp, same), TSLS_ERR_MATCH_IMPOSSIBLE);
    tsls_diploid_free(&d);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

/* Reuse the solver across a failed run, dense observations and a
 * long missing stretch. */
static void
test_diploid_replay(void)
{
    const double time[] = { 0, 0, 1 };
    const edge_spec_t edges[] = { { 0, 59, 2, 0 }, { 0, 59, 2, 1 } };
    mutation_spec_t mutations[59];
    tsls_allele_t g[59];
    double norm[59], gp[177], same[59];
    double rho[59] = { 0 }, mu[59] = { 0 };
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_diploid_t d;
    tsk_id_t j;

    for (j = 0; j < 59; j++) {
        mutations[j] = (mutation_spec_t) { j, 0, "C" };
        g[j] = TSLS_MISSING_DATA;
    }
    build_unit_sites_ts(&ts, 59, 3, time, 2, edges, 59, mutations);
    CU_ASSERT_EQUAL_FATAL(tsls_index_init(&index, &ts, NULL, NULL), 0);
    CU_ASSERT_EQUAL_FATAL(tsls_diploid_alloc(&d, &index, fixture_model), 0);
    rho[20] = rho[40] = 1;
    mu[49] = 1;
    CU_ASSERT_EQUAL(
        tsls_diploid_run(&d, g, rho, mu, 4, norm, gp, same), TSLS_ERR_MATCH_IMPOSSIBLE);
    mu[49] = 0;
    memset(g, 0, sizeof(g));
    CU_ASSERT_EQUAL_FATAL(tsls_diploid_run(&d, g, rho, mu, 4, norm, gp, same), 0);
    for (j = 0; j < 59; j++) {
        g[j] = TSLS_MISSING_DATA;
    }
    CU_ASSERT_EQUAL_FATAL(tsls_diploid_run(&d, g, rho, mu, 4, norm, gp, same), 0);
    for (j = 0; j < 59; j++) {
        CU_ASSERT_DOUBLE_EQUAL(gp[3 * j], 4.0 / 9, 1e-14);
        CU_ASSERT_DOUBLE_EQUAL(gp[3 * j + 1], 4.0 / 9, 1e-14);
        CU_ASSERT_DOUBLE_EQUAL(gp[3 * j + 2], 1.0 / 9, 1e-14);
    }
    tsls_diploid_free(&d);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

/* With no recombination the first typed call forces both copies onto
 * node 0. The four subsequent calls each give it weight mu per homolog.
 * Every forward normalisation factor is representable, but in reverse
 * the joint weight of (0,0) underflows. Check both the posterior at a
 * missing site and the reverse observation, then reuse the same object. */
static void
test_diploid_small_mismatch(void)
{
    const double time[] = { 0, 0, 1 };
    const edge_spec_t edges[] = { { 0, 7, 2, 0 }, { 0, 7, 2, 1 } };
    mutation_spec_t mutations[7];
    tsls_allele_t g[] = { -1, 2, -1, 0, 0, 0, 0 };
    double rho[7] = { 0 }, mu[7] = { 0 };
    double norm[7], gp[21], same[7];
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_diploid_t d;
    tsk_id_t j;

    for (j = 0; j < 7; j++) {
        mutations[j] = (mutation_spec_t) { j, 0, "C" };
    }
    build_unit_sites_ts(&ts, 7, 3, time, 2, edges, 7, mutations);
    CU_ASSERT_EQUAL_FATAL(tsls_index_init(&index, &ts, NULL, NULL), 0);
    CU_ASSERT_EQUAL_FATAL(tsls_diploid_alloc(&d, &index, fixture_model), 0);
    for (j = 3; j < 7; j++) {
        mu[j] = 1e-50;
    }
    CU_ASSERT_EQUAL(
        tsls_diploid_run(&d, g, rho, mu, 2, norm, gp, same), TSLS_ERR_MATCH_IMPOSSIBLE);
    g[2] = 2;
    CU_ASSERT_EQUAL(
        tsls_diploid_run(&d, g, rho, mu, 2, norm, gp, same), TSLS_ERR_MATCH_IMPOSSIBLE);
    for (j = 3; j < 7; j++) {
        mu[j] = 1e-30;
    }
    CU_ASSERT_EQUAL_FATAL(tsls_diploid_run(&d, g, rho, mu, 2, norm, gp, same), 0);
    CU_ASSERT_DOUBLE_EQUAL(gp[2], 1, 1e-14);
    for (j = 3; j < 7; j++) {
        CU_ASSERT_DOUBLE_EQUAL(norm[j], 1e-60, 1e-72);
    }
    tsls_diploid_free(&d);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

static void
test_diploid(void)
{
    const double time[] = { 0, 0, 1 };
    const edge_spec_t edges[] = { { 0, 4, 2, 0 }, { 0, 4, 2, 1 } };
    const double positions[] = { 1, 2, 3 };
    const mutation_spec_t mutations[] = { { 0, 0, "C" }, { 1, 0, "C" }, { 2, 0, "C" } };
    double rho[] = { 0, 0, 0 }, mu[] = { 0, 0, 0 };
    tsls_allele_t g[] = { 1, TSLS_MISSING_DATA, 1 };
    double norm[3], gp[9], same[3];
    tsk_treeseq_t ts;
    tsls_index_t index;
    tsls_diploid_t d;
    int rank;

    build_ts(&ts, 4, 3, time, 2, edges, 3, positions, 3, mutations);
    CU_ASSERT_EQUAL_FATAL(tsls_index_init(&index, &ts, NULL, NULL), 0);
    CU_ASSERT_EQUAL(tsls_diploid_alloc(&d, &index, -1), TSLS_ERR_BAD_PARAM_VALUE);
    tsls_diploid_free(&d);
    CU_ASSERT_EQUAL_FATAL(tsls_diploid_alloc(&d, &index, fixture_model), 0);
    CU_ASSERT_EQUAL(
        tsls_diploid_run(&d, g, rho, mu, 3, norm, gp, same), TSLS_ERR_BAD_PARAM_VALUE);
    for (rank = -1; rank <= 0; rank++) {
        CU_ASSERT_EQUAL(tsls_diploid_run(&d, g, rho, mu, rank, norm, gp, same),
            TSLS_ERR_BAD_PARAM_VALUE);
    }
    g[2] = 3;
    CU_ASSERT_EQUAL(
        tsls_diploid_run(&d, g, rho, mu, 2, norm, gp, same), TSLS_ERR_BAD_PARAM_VALUE);
    g[2] = 0;
    CU_ASSERT_EQUAL(
        tsls_diploid_run(&d, g, rho, mu, 2, norm, gp, same), TSLS_ERR_MATCH_IMPOSSIBLE);
    g[2] = 1;
    for (rank = 1; rank <= 8; rank *= 2) {
        CU_ASSERT_EQUAL_FATAL(tsls_diploid_run(&d, g, rho, mu, rank, norm, gp, same), 0);
        CU_ASSERT_DOUBLE_EQUAL(norm[0], 4.0 / 9, 1e-14);
        CU_ASSERT_DOUBLE_EQUAL(norm[1], 1, 1e-14);
        CU_ASSERT_DOUBLE_EQUAL(norm[2], 1, 1e-14);
        CU_ASSERT_DOUBLE_EQUAL(same[0], 1, 1e-14);
        CU_ASSERT_DOUBLE_EQUAL(gp[4], 1, 1e-14);
    }
    tsls_diploid_free(&d);
    tsls_index_free(&index);
    tsk_treeseq_free(&ts);
}

static void
handle_cunit_error(void)
{
    fprintf(stderr, "CUnit error occured: %d: %s\n", CU_get_error(), CU_get_error_msg());
    exit(EXIT_FAILURE);
}

/* Run the tests in which the model matters with the fixtures in the
 * specified model: those that compare the algorithms with the
 * reference on trees that nodes enter and leave, and those of the rates
 * and the pruning, which depend on the number of nodes that a
 * recombination chooses among. They run fewer of their random examples
 * than in the default model (see fixture_repetitions). The tests of what
 * is the same in every model run in the default model only: the sets and
 * caches of the sparse algorithm, the windows, which test_tree_transitions
 * runs every one of on its trees, the statistics and the memory. */
static void
run_with_model(int model)
{
    fixture_model = model;
    test_against_reference();
    test_match_impossible();
    test_tree_transitions();
    test_viterbi_boundaries();
    test_best_node_returns();
    test_breakpoint_ranges();
    test_missing_data();
    test_allele_probabilities();
    test_diploid();
    test_diploid_replay();
    test_diploid_small_mismatch();
    test_diploid_inputs();
    test_diploid_transitions();
    test_diploid_against_reference();
    test_pruning();
    test_certain_recombination();
    test_small_recombination();
    test_tied_breakpoints();
    test_allele_probabilities_precision();
    fixture_model = TSLS_MODEL_ALL_NODES;
}

static void
test_tree_nodes_model(void)
{
    run_with_model(TSLS_MODEL_TREE_NODES);
}

static void
test_conserving_model(void)
{
    run_with_model(TSLS_MODEL_CONSERVING);
}

int
main(int argc, char **argv)
{
    int ret;
    CU_pTest test;
    CU_pSuite suite;
    CU_TestInfo tests[] = {
        { "test_allele_encoding", test_allele_encoding },
        { "test_forest_matching", test_forest_matching },
        { "test_bad_inputs", test_bad_inputs },
        { "test_params_change", test_params_change },
        { "test_against_reference", test_against_reference },
        { "test_blockalloc", test_blockalloc },
        { "test_free_zeroed", test_free_zeroed },
        { "test_many_alleles", test_many_alleles },
        { "test_num_tree_nodes", test_num_tree_nodes },
        { "test_no_sites", test_no_sites },
        { "test_bad_arguments", test_bad_arguments },
        { "test_match_impossible", test_match_impossible },
        { "test_tree_transitions", test_tree_transitions },
        { "test_best_node_returns", test_best_node_returns },
        { "test_breakpoint_ranges", test_breakpoint_ranges },
        { "test_walk_caches", test_walk_caches },
        { "test_sparse_sites", test_sparse_sites },
        { "test_sparse_many_nodes", test_sparse_many_nodes },
        { "test_matrix_block_too_small", test_matrix_block_too_small },
        { "test_windows", test_windows },
        { "test_viterbi_boundaries", test_viterbi_boundaries },
        { "test_missing_data", test_missing_data },
        { "test_diploid", test_diploid },
        { "test_diploid_replay", test_diploid_replay },
        { "test_diploid_small_mismatch", test_diploid_small_mismatch },
        { "test_diploid_inputs", test_diploid_inputs },
        { "test_diploid_transitions", test_diploid_transitions },
        { "test_diploid_against_reference", test_diploid_against_reference },
        { "test_allele_probabilities", test_allele_probabilities },
        { "test_pruning", test_pruning },
        { "test_statistics", test_statistics },
        { "test_stamp_wraparound", test_stamp_wraparound },
        { "test_traceback_realloc", test_traceback_realloc },
        { "test_certain_recombination", test_certain_recombination },
        { "test_small_recombination", test_small_recombination },
        { "test_tied_breakpoints", test_tied_breakpoints },
        { "test_allele_probabilities_precision", test_allele_probabilities_precision },
        { "test_release_memory", test_release_memory },
        { "test_strerror", test_strerror },
        { "test_tree_nodes_model", test_tree_nodes_model },
        { "test_conserving_model", test_conserving_model },
        { NULL, NULL },
    };

    if (CUE_SUCCESS != CU_initialize_registry()) {
        handle_cunit_error();
    }
    suite = CU_add_suite("tsls", tsls_suite_init, tsls_suite_cleanup);
    if (NULL == suite) {
        handle_cunit_error();
    }
    for (ret = 0; tests[ret].pName != NULL; ret++) {
        if (NULL == CU_add_test(suite, tests[ret].pName, tests[ret].pTestFunc)) {
            handle_cunit_error();
        }
    }
    CU_basic_set_mode(CU_BRM_VERBOSE);
    if (argc == 1) {
        CU_basic_run_tests();
    } else {
        test = CU_get_test_by_name(argv[1], suite);
        if (test == NULL) {
            printf("Test '%s' not found\n", argv[1]);
        } else {
            CU_basic_run_test(suite, test);
        }
    }
    ret = CU_get_number_of_tests_failed() != 0;
    CU_cleanup_registry();
    return ret;
}
