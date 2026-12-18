
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <Python.h>
#include <numpy/arrayobject.h>
#include <structmember.h>
#include <stdbool.h>
#include <string.h>

#include "lib/tsls.h"

#if PY_MAJOR_VERSION >= 3
#define IS_PY3K
#endif

#define MODULE_DOC "Low-level tsls HMM interface."

static PyObject *TslsLibraryError;
static PyObject *TslsMatchImpossible;

#include "tskit_lwt_interface.h"

typedef struct {
    PyObject_HEAD
    tsk_treeseq_t *tree_sequence;
    tsls_index_t *index;
} Index;

static void
handle_library_error(int err)
{
    if (err == TSLS_ERR_NO_MEMORY) {
        PyErr_NoMemory();
    } else if (err == TSLS_ERR_MATCH_IMPOSSIBLE || err == TSLS_ERR_ZERO_PATH_WEIGHT
               || err == TSLS_ERR_MATCH_IMPOSSIBLE_EXTREME_MUTATION_PROBA
               || err == TSLS_ERR_MATCH_IMPOSSIBLE_ZERO_RECOMB_PRECISION) {
        PyErr_Format(TslsMatchImpossible, "%s", tsls_strerror(err));
    } else if (err == TSLS_ERR_BAD_HAPLOTYPE_ALLELE || err == TSLS_ERR_UNKNOWN_ALLELE
               || err == TSLS_ERR_TOO_MANY_ALLELES || err == TSLS_ERR_DUPLICATE_ALLELE
               || err == TSLS_ERR_BAD_SITE_RANGE
               || err == TSLS_ERR_BAD_NORMALISATION_FACTOR || err == TSLS_ERR_BAD_PRUNING
               || err == TSLS_ERR_BAD_PARAM_VALUE) {
        /* Errors in the inputs */
        PyErr_Format(PyExc_ValueError, "%s", tsls_strerror(err));
    } else {
        PyErr_Format(TslsLibraryError, "%s", tsls_strerror(err));
    }
}

/*===================================================================
 * Index
 *===================================================================
 */

/* The read-only data the HMM needs from a tree sequence: a tsk_treeseq_t
 * built from the dictionary encoding of its tables, and its tsls_index_t
 * for the specified alleles. It can be shared between the objects that run
 * the algorithms (including in different threads). */

static int
Index_check_state(Index *self)
{
    int ret = 0;
    if (self->tree_sequence == NULL || self->index == NULL) {
        PyErr_SetString(PyExc_SystemError, "Index not initialised");
        ret = -1;
    }
    return ret;
}

static void
Index_dealloc(Index *self)
{
    if (self->index != NULL) {
        tsls_index_free(self->index);
        PyMem_Free(self->index);
        self->index = NULL;
    }
    if (self->tree_sequence != NULL) {
        tsk_treeseq_free(self->tree_sequence);
        PyMem_Free(self->tree_sequence);
        self->tree_sequence = NULL;
    }
    Py_TYPE(self)->tp_free((PyObject *) self);
}

/* Initialise from the dictionary encoding of the tables and, optionally, the
 * alleles of each site: alleles is the concatenation of the sites' lists of
 * alleles (strings), and num_alleles the number of alleles in each site's
 * list. The tables are read into a table collection that the tree sequence
 * then owns, so they are copied once. The indexes are only built if the
 * dictionary does not have them. */
static int
Index_init(Index *self, PyObject *args, PyObject *kwds)
{
    int ret = -1;
    int err;
    PyObject *tables_dict = NULL;
    tsk_table_collection_t *tables = NULL;
    tsk_flags_t options = TSK_TAKE_OWNERSHIP;
    PyObject *alleles = Py_None;
    PyObject *num_alleles = Py_None;
    PyObject *alleles_seq = NULL;
    PyArrayObject *num_alleles_array = NULL;
    const char **alleles_data = NULL;
    const tsk_size_t *num_alleles_data = NULL;
    Py_ssize_t j, total_alleles;
    tsk_size_t num_sites;
    uint64_t total;
    static char *kwlist[] = { "tables", "alleles", "num_alleles", NULL };

    self->tree_sequence = NULL;
    self->index = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!|OO", kwlist, &PyDict_Type,
            &tables_dict, &alleles, &num_alleles)) {
        goto out;
    }
    if ((alleles == Py_None) != (num_alleles == Py_None)) {
        PyErr_SetString(
            PyExc_ValueError, "alleles and num_alleles must be specified together");
        goto out;
    }
    /* The tree sequence frees the tables, so they are allocated with malloc */
    tables = malloc(sizeof(*tables));
    if (tables == NULL) {
        PyErr_NoMemory();
        goto out;
    }
    err = tsk_table_collection_init(tables, 0);
    if (err != 0) {
        handle_tskit_error(err);
        goto out;
    }
    if (parse_table_collection_dict(tables, tables_dict) != 0) {
        goto out;
    }
    if (!tsk_table_collection_has_index(tables, 0)) {
        options |= TSK_TS_INIT_BUILD_INDEXES;
    }
    self->tree_sequence = PyMem_Calloc(1, sizeof(*self->tree_sequence));
    if (self->tree_sequence == NULL) {
        PyErr_NoMemory();
        goto out;
    }
    err = tsk_treeseq_init(self->tree_sequence, tables, options);
    /* The tree sequence owns the tables, whether or not this failed */
    tables = NULL;
    if (err != 0) {
        handle_tskit_error(err);
        goto out;
    }
    if (alleles != Py_None) {
        num_sites = tsk_treeseq_get_num_sites(self->tree_sequence);
        alleles_seq = PySequence_Fast(alleles, "alleles must be a sequence");
        if (alleles_seq == NULL) {
            goto out;
        }
        num_alleles_array = (PyArrayObject *) PyArray_FROMANY(
            num_alleles, NPY_UINT64, 1, 1, NPY_ARRAY_IN_ARRAY);
        if (num_alleles_array == NULL) {
            goto out;
        }
        if (PyArray_DIM(num_alleles_array, 0) != (npy_intp) num_sites) {
            PyErr_SetString(
                PyExc_ValueError, "num_alleles must have one entry for each site");
            goto out;
        }
        num_alleles_data = PyArray_DATA(num_alleles_array);
        total = 0;
        for (j = 0; j < (Py_ssize_t) num_sites; j++) {
            total += num_alleles_data[j];
        }
        total_alleles = PySequence_Fast_GET_SIZE(alleles_seq);
        if (total != (uint64_t) total_alleles) {
            PyErr_SetString(PyExc_ValueError,
                "The number of alleles must be the sum of num_alleles");
            goto out;
        }
        alleles_data = PyMem_Calloc((size_t) total_alleles + 1, sizeof(*alleles_data));
        if (alleles_data == NULL) {
            PyErr_NoMemory();
            goto out;
        }
        for (j = 0; j < total_alleles; j++) {
            /* The UTF-8 buffer lives as long as the string */
            alleles_data[j] = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(alleles_seq, j));
            if (alleles_data[j] == NULL) {
                goto out;
            }
        }
    }
    self->index = PyMem_Calloc(1, sizeof(*self->index));
    if (self->index == NULL) {
        PyErr_NoMemory();
        goto out;
    }
    err = tsls_index_init(
        self->index, self->tree_sequence, alleles_data, num_alleles_data);
    if (err != 0) {
        handle_library_error(err);
        goto out;
    }
    ret = 0;
out:
    if (tables != NULL) {
        tsk_table_collection_free(tables);
        free(tables);
    }
    PyMem_Free(alleles_data);
    Py_XDECREF(alleles_seq);
    Py_XDECREF(num_alleles_array);
    return ret;
}

/* Return a new int64 array of one of the index's counts for each site. */
static PyObject *
Index_site_counts(Index *self, const tsk_size_t *counts)
{
    PyArrayObject *array = NULL;
    npy_intp dims[1];
    int64_t *data;
    tsk_size_t j;

    dims[0] = (npy_intp) self->index->num_sites;
    array = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_INT64);
    if (array == NULL) {
        goto out;
    }
    data = PyArray_DATA(array);
    for (j = 0; j < self->index->num_sites; j++) {
        data[j] = (int64_t) counts[j];
    }
out:
    return (PyObject *) array;
}

static PyObject *
Index_get_num_alleles(Index *self, void *closure)
{
    PyObject *ret = NULL;

    if (Index_check_state(self) != 0) {
        goto out;
    }
    ret = Index_site_counts(self, self->index->num_alleles);
out:
    return ret;
}

static PyObject *
Index_get_num_tree_nodes(Index *self, void *closure)
{
    PyObject *ret = NULL;

    if (Index_check_state(self) != 0) {
        goto out;
    }
    ret = Index_site_counts(self, self->index->num_tree_nodes);
out:
    return ret;
}

static PyGetSetDef Index_getsetters[] = {
    { "num_alleles", (getter) Index_get_num_alleles, NULL,
        "The number of alleles at each site" },
    { "num_tree_nodes", (getter) Index_get_num_tree_nodes, NULL,
        "The number of nodes in the tree at each site" },
    { NULL } /* Sentinel */
};

static PyTypeObject IndexType = {
    // clang-format off
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_tsls.Index",
    .tp_basicsize = sizeof(Index),
    .tp_dealloc = (destructor) Index_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "Index objects",
    .tp_getset = Index_getsetters,
    .tp_init = (initproc) Index_init,
    .tp_new = PyType_GenericNew,
    // clang-format on
};

/*===================================================================
 * The algorithms
 *===================================================================
 */

/* Each algorithm is a type that holds the library's struct for it and a
 * reference to the Index, which the struct borrows. An object must not be
 * used by two threads at once; objects in different threads can share an
 * Index. */

/* Parse the arguments of the constructor of an algorithm: the Index, the
 * model and, if flags is not NULL, extended_checks. Returns a borrowed
 * reference to the Index, or NULL with an exception set. */
static Index *
parse_algorithm_args(PyObject *args, PyObject *kwds, int *model, int *flags)
{
    Index *ret = NULL;
    static char *kwlist[] = { "index", "extended_checks", "model", NULL };
    static char *kwlist_no_checks[] = { "index", "model", NULL };
    Index *index = NULL;
    int extended_checks = 0;

    *model = TSLS_MODEL_ALL_NODES;
    if (flags == NULL) {
        if (!PyArg_ParseTupleAndKeywords(
                args, kwds, "O!|i", kwlist_no_checks, &IndexType, &index, model)) {
            goto out;
        }
    } else {
        if (!PyArg_ParseTupleAndKeywords(args, kwds, "O!|ii", kwlist, &IndexType, &index,
                &extended_checks, model)) {
            goto out;
        }
        *flags = extended_checks ? TSLS_EXTENDED_CHECKS : 0;
    }
    if (Index_check_state(index) != 0) {
        goto out;
    }
    ret = index;
out:
    return ret;
}

/* Define the struct of the type Name for the library's tsls_<name>_t, with
 * its check that it is initialised, its dealloc and its init. ALLOC is
 * called with the library's struct, the library's index, the model and the
 * flags, which are only arguments of the constructor if WITH_CHECKS. An
 * object whose init fails is left uninitialised, so that it cannot be
 * run. */
#define DEFINE_ALGORITHM(Name, name, ALLOC, WITH_CHECKS)                                \
    typedef struct {                                                                    \
        PyObject_HEAD                                                                   \
        tsls_##name##_t *name;                                                          \
        Index *index;                                                                   \
    } Name;                                                                             \
                                                                                        \
    static int Name##_check_state(Name *self)                                           \
    {                                                                                   \
        int ret = 0;                                                                    \
        if (self->name == NULL) {                                                       \
            PyErr_SetString(PyExc_SystemError, #Name " not initialised");               \
            ret = -1;                                                                   \
        }                                                                               \
        return ret;                                                                     \
    }                                                                                   \
                                                                                        \
    static void Name##_dealloc(Name *self)                                              \
    {                                                                                   \
        if (self->name != NULL) {                                                       \
            tsls_##name##_free(self->name);                                             \
            PyMem_Free(self->name);                                                     \
            self->name = NULL;                                                          \
        }                                                                               \
        Py_XDECREF(self->index);                                                        \
        Py_TYPE(self)->tp_free((PyObject *) self);                                      \
    }                                                                                   \
                                                                                        \
    static int Name##_init(Name *self, PyObject *args, PyObject *kwds)                  \
    {                                                                                   \
        int ret = -1;                                                                   \
        int err;                                                                        \
        int model;                                                                      \
        int flags = 0;                                                                  \
        Index *index;                                                                   \
                                                                                        \
        self->name = NULL;                                                              \
        self->index = NULL;                                                             \
        index                                                                           \
            = parse_algorithm_args(args, kwds, &model, (WITH_CHECKS) ? &flags : NULL);  \
        if (index == NULL) {                                                            \
            goto out;                                                                   \
        }                                                                               \
        self->index = index;                                                            \
        Py_INCREF(self->index);                                                         \
        self->name = PyMem_Calloc(1, sizeof(*self->name));                              \
        if (self->name == NULL) {                                                       \
            PyErr_NoMemory();                                                           \
            goto out;                                                                   \
        }                                                                               \
        err = ALLOC(self->name, index->index, model, flags);                            \
        if (err != 0) {                                                                 \
            handle_library_error(err);                                                  \
            tsls_##name##_free(self->name);                                             \
            PyMem_Free(self->name);                                                     \
            self->name = NULL;                                                          \
            goto out;                                                                   \
        }                                                                               \
        ret = 0;                                                                        \
    out:                                                                                \
        return ret;                                                                     \
    }

/* A tsls_allele_probabilities_t has no checks to switch on. */
static int
allele_probabilities_alloc(tsls_allele_probabilities_t *allele_probabilities,
    const tsls_index_t *index, int model, int flags)
{
    (void) flags;
    return tsls_allele_probabilities_alloc(allele_probabilities, index, model);
}

static int
tsls_diploid_alloc_adapter(
    tsls_diploid_t *diploid, const tsls_index_t *index, int model, int flags)
{
    (void) flags;
    return tsls_diploid_alloc(diploid, index, model);
}

DEFINE_ALGORITHM(Diploid, diploid, tsls_diploid_alloc_adapter, false)
DEFINE_ALGORITHM(Viterbi, viterbi, tsls_viterbi_alloc, true)
DEFINE_ALGORITHM(LogLikelihood, log_likelihood, tsls_log_likelihood_alloc, true)
DEFINE_ALGORITHM(PathSampler, path_sampler, tsls_path_sampler_alloc, true)
DEFINE_ALGORITHM(Forward, forward, tsls_forward_alloc, true)
DEFINE_ALGORITHM(Backward, backward, tsls_backward_alloc, true)
DEFINE_ALGORITHM(
    AlleleProbabilities, allele_probabilities, allele_probabilities_alloc, false)

/*===================================================================
 * Inputs and outputs of the runs
 *===================================================================
 */

/* Return a new reference to the specified probabilities as an array of
 * doubles with a value for each site, or NULL with an exception set. */
static PyArrayObject *
parse_probability(PyObject *probability, const char *name, size_t num_sites)
{
    PyArrayObject *ret = NULL;
    PyArrayObject *array = NULL;

    array = (PyArrayObject *) PyArray_FROMANY(
        probability, NPY_FLOAT64, 1, 1, NPY_ARRAY_IN_ARRAY);
    if (array == NULL) {
        goto out;
    }
    if (PyArray_DIM(array, 0) != (npy_intp) num_sites) {
        PyErr_Format(PyExc_ValueError, "Size of %s array must be num_sites", name);
        goto out;
    }
    ret = array;
    array = NULL;
out:
    Py_XDECREF(array);
    return ret;
}

/* Return a new reference to the specified haplotype as an array with a value
 * for each site, or NULL with an exception set. */
static PyArrayObject *
parse_query(PyObject *haplotype, size_t num_sites, const char *name)
{
    PyArrayObject *ret = NULL;
    PyArrayObject *array = NULL;

    array = (PyArrayObject *) PyArray_FROMANY(
        haplotype, NPY_INT8, 1, 1, NPY_ARRAY_IN_ARRAY);
    if (array == NULL) {
        goto out;
    }
    if (PyArray_DIM(array, 0) != (npy_intp) num_sites) {
        PyErr_Format(PyExc_ValueError, "Incorrect size for input %s.", name);
        goto out;
    }
    ret = array;
    array = NULL;
out:
    Py_XDECREF(array);
    return ret;
}

/* Return the compressed matrix as a tuple of flat arrays
 * (normalisation_factor, offsets, nodes, values[, flags]), where the values
 * at site j are values[offsets[j]: offsets[j + 1]] and similarly for nodes
 * and flags. */
static PyObject *
compressed_matrix_to_tuple(const tsls_compressed_matrix_t *cm, bool with_flags)
{
    PyObject *ret = NULL;
    PyArrayObject *norm = NULL;
    PyArrayObject *offsets = NULL;
    PyArrayObject *nodes = NULL;
    PyArrayObject *values = NULL;
    PyArrayObject *flags = NULL;
    const size_t num_sites = cm->num_sites;
    npy_intp dims[1];
    uint64_t *offsets_data;
    tsk_id_t *nodes_data;
    double *values_data;
    int8_t *flags_data = NULL;
    size_t j, k, offset;

    dims[0] = (npy_intp) num_sites;
    norm = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    dims[0] = (npy_intp) num_sites + 1;
    offsets = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_UINT64);
    dims[0] = (npy_intp) tsls_compressed_matrix_get_total_values(cm);
    nodes = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_INT32);
    values = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    flags = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_INT8);
    if (norm == NULL || offsets == NULL || nodes == NULL || values == NULL
        || flags == NULL) {
        goto out;
    }
    memcpy(PyArray_DATA(norm), cm->normalisation_factor, num_sites * sizeof(double));
    offsets_data = PyArray_DATA(offsets);
    nodes_data = PyArray_DATA(nodes);
    values_data = PyArray_DATA(values);
    flags_data = PyArray_DATA(flags);
    offset = 0;
    for (j = 0; j < num_sites; j++) {
        offsets_data[j] = offset;
        for (k = 0; k < cm->num_values[j]; k++) {
            nodes_data[offset] = cm->nodes[j][k];
            values_data[offset] = cm->values[j][k];
            flags_data[offset] = cm->flags[j] == NULL ? -1 : cm->flags[j][k];
            offset++;
        }
    }
    offsets_data[num_sites] = offset;
    if (with_flags) {
        ret = Py_BuildValue("(NNNNN)", norm, offsets, nodes, values, flags);
        flags = NULL;
    } else {
        ret = Py_BuildValue("(NNNN)", norm, offsets, nodes, values);
    }
    if (ret == NULL) {
        goto out;
    }
    norm = NULL;
    offsets = NULL;
    nodes = NULL;
    values = NULL;
out:
    Py_XDECREF(norm);
    Py_XDECREF(offsets);
    Py_XDECREF(nodes);
    Py_XDECREF(values);
    Py_XDECREF(flags);
    return ret;
}

/* The inputs of every run: the haplotype and the recombination and mismatch
 * probabilities, as arrays with an entry for each site. */
typedef struct {
    PyArrayObject *haplotype;
    PyArrayObject *recombination;
    PyArrayObject *mismatch;
} run_inputs_t;

static void
run_inputs_free(run_inputs_t *self)
{
    Py_XDECREF(self->haplotype);
    Py_XDECREF(self->recombination);
    Py_XDECREF(self->mismatch);
}

/* Returns -1 with an exception set if an input is not an array of the right
 * type with a value for each site. The inputs must be freed in either
 * case. */
static int
run_inputs_parse(run_inputs_t *self, const tsls_index_t *index, PyObject *haplotype,
    PyObject *recombination, PyObject *mismatch, const char *name)
{
    int ret = -1;

    memset(self, 0, sizeof(*self));
    self->haplotype = parse_query(haplotype, index->num_sites, name);
    if (self->haplotype == NULL) {
        goto out;
    }
    self->recombination
        = parse_probability(recombination, "recombination", index->num_sites);
    if (self->recombination == NULL) {
        goto out;
    }
    self->mismatch = parse_probability(mismatch, "mismatch", index->num_sites);
    if (self->mismatch == NULL) {
        goto out;
    }
    ret = 0;
out:
    return ret;
}

/* The arrays that a path is returned in, which have room for a segment for
 * each site, and the haplotype that it gives. */
typedef struct {
    PyArrayObject *left;
    PyArrayObject *right;
    PyArrayObject *parent;
    PyArrayObject *match;
} path_arrays_t;

static void
path_arrays_free(path_arrays_t *self)
{
    Py_XDECREF(self->left);
    Py_XDECREF(self->right);
    Py_XDECREF(self->parent);
    Py_XDECREF(self->match);
}

/* Returns -1 with an exception set if the arrays cannot be made. They must
 * be freed in either case. */
static int
path_arrays_alloc(path_arrays_t *self, size_t num_sites)
{
    int ret = -1;
    npy_intp dims[1];

    dims[0] = (npy_intp) num_sites;
    self->left = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    self->right = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    self->parent = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_INT32);
    self->match = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_INT8);
    if (self->left == NULL || self->right == NULL || self->parent == NULL
        || self->match == NULL) {
        goto out;
    }
    /* Sites outside [start, end) aren't matched, and are missing data */
    memset(PyArray_DATA(self->match), 0xff, num_sites);
    ret = 0;
out:
    return ret;
}

/* Set value to the seed, an integer that fits in 64 unsigned bits. Returns
 * -1 with an exception set if it is not one. */
static int
parse_seed(PyObject *seed, uint64_t *value)
{
    int ret = -1;
    PyObject *seed_index = PyNumber_Index(seed);

    if (seed_index == NULL) {
        goto out;
    }
    *value = PyLong_AsUnsignedLongLong(seed_index);
    Py_DECREF(seed_index);
    if (PyErr_Occurred()) {
        goto out;
    }
    ret = 0;
out:
    return ret;
}

/* Allocate a matrix whose blocks are large enough for the values of any
 * site. Returns -1 with an exception set if it cannot be allocated; it must
 * be freed in either case. */
static int
compressed_matrix_alloc(tsls_compressed_matrix_t *cm, const tsls_index_t *index)
{
    int ret = 0;
    int err = tsls_compressed_matrix_alloc(
        cm, index->num_sites, 2 * (index->num_nodes + 1) * sizeof(double));

    if (err != 0) {
        handle_library_error(err);
        ret = -1;
    }
    return ret;
}

/*===================================================================
 * Viterbi
 *===================================================================
 */

/* Returns (path_length, left, right, parent, matched_haplotype, left_min,
 * left_max, statistics), and then the compressed matrix if with_matrix. The
 * statistics of the run are (mean_traceback_size, mean_num_values,
 * max_num_values, mean_num_updated, mean_delta_size, num_sparse_sites). */
static PyObject *
Viterbi_run_path(Viterbi *self, PyObject *args, PyObject *kwds, bool with_matrix)
{
    int err;
    PyObject *ret = NULL;
    PyObject *matrix = NULL;
    PyObject *statistics = NULL;
    static char *kwlist[] = { "haplotype", "recombination", "mismatch", "start", "end",
        "prune_threshold", "sparse_min_sites", "seed", NULL };
    static char *matrix_kwlist[] = { "haplotype", "recombination", "mismatch", "start",
        "end", "prune_threshold", "seed", NULL };
    PyObject *seed = Py_None;
    PyObject *haplotype = NULL;
    PyObject *recombination = NULL;
    PyObject *mismatch = NULL;
    run_inputs_t inputs = { NULL, NULL, NULL };
    path_arrays_t path = { NULL, NULL, NULL, NULL };
    PyArrayObject *left_min = NULL;
    PyArrayObject *left_max = NULL;
    tsls_viterbi_options_t options = { 0, false, 0 };
    tsls_compressed_matrix_t cm;
    bool cm_allocated = false;
    const tsls_index_t *index;
    size_t num_edges;
    int start, end;
    int sparse_min_sites = TSLS_DEFAULT_SPARSE_MIN_SITES;
    npy_intp dims[1];

    if (Viterbi_check_state(self) != 0) {
        goto out;
    }
    if (with_matrix) {
        if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOii|d$O", matrix_kwlist,
                &haplotype, &recombination, &mismatch, &start, &end,
                &options.prune_threshold, &seed)) {
            goto out;
        }
    } else {
        if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOii|di$O", kwlist, &haplotype,
                &recombination, &mismatch, &start, &end, &options.prune_threshold,
                &sparse_min_sites, &seed)) {
            goto out;
        }
        /* Set for every run, so that it never carries over from the last */
        err = tsls_viterbi_set_sparse_min_sites(self->viterbi, sparse_min_sites);
        if (err != 0) {
            handle_library_error(err);
            goto out;
        }
    }
    if (seed != Py_None) {
        if (parse_seed(seed, &options.seed) != 0) {
            goto out;
        }
        options.sample_ties = true;
    }
    index = self->index->index;
    if (run_inputs_parse(&inputs, index, haplotype, recombination, mismatch, "haplotype")
        != 0) {
        goto out;
    }
    if (path_arrays_alloc(&path, index->num_sites) != 0) {
        goto out;
    }
    dims[0] = (npy_intp) index->num_sites;
    left_min = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    left_max = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    if (left_min == NULL || left_max == NULL) {
        goto out;
    }
    if (with_matrix) {
        cm_allocated = true;
        if (compressed_matrix_alloc(&cm, index) != 0) {
            goto out;
        }
    }
    Py_BEGIN_ALLOW_THREADS
    err = tsls_viterbi_run(self->viterbi, PyArray_DATA(inputs.haplotype),
        PyArray_DATA(inputs.recombination), PyArray_DATA(inputs.mismatch), &options,
        (tsk_id_t) start, (tsk_id_t) end, PyArray_DATA(path.match), &num_edges,
        PyArray_DATA(path.left), PyArray_DATA(path.right), PyArray_DATA(path.parent),
        PyArray_DATA(left_min), PyArray_DATA(left_max), with_matrix ? &cm : NULL);
    Py_END_ALLOW_THREADS
    if (err != 0) {
        handle_library_error(err);
        goto out;
    }
    statistics
        = Py_BuildValue("(ddnddn)", tsls_viterbi_get_mean_traceback_size(self->viterbi),
            tsls_viterbi_get_mean_num_values(self->viterbi),
            (Py_ssize_t) self->viterbi->stats_max_values,
            tsls_viterbi_get_mean_num_updated(self->viterbi),
            tsls_viterbi_get_mean_delta_size(self->viterbi),
            (Py_ssize_t) self->viterbi->num_sparse_sites);
    if (statistics == NULL) {
        goto out;
    }
    if (with_matrix) {
        matrix = compressed_matrix_to_tuple(&cm, true);
        if (matrix == NULL) {
            goto out;
        }
        ret = Py_BuildValue("(kOOOOOOOO)", (unsigned long) num_edges, path.left,
            path.right, path.parent, path.match, left_min, left_max, statistics, matrix);
    } else {
        ret = Py_BuildValue("(kOOOOOOO)", (unsigned long) num_edges, path.left,
            path.right, path.parent, path.match, left_min, left_max, statistics);
    }
out:
    if (cm_allocated) {
        tsls_compressed_matrix_free(&cm);
    }
    run_inputs_free(&inputs);
    path_arrays_free(&path);
    Py_XDECREF(left_min);
    Py_XDECREF(left_max);
    Py_XDECREF(statistics);
    Py_XDECREF(matrix);
    return ret;
}

static PyObject *
Viterbi_run(Viterbi *self, PyObject *args, PyObject *kwds)
{
    return Viterbi_run_path(self, args, kwds, false);
}

static PyObject *
Viterbi_run_matrix(Viterbi *self, PyObject *args, PyObject *kwds)
{
    return Viterbi_run_path(self, args, kwds, true);
}

/* The GIL is held, so that no other thread reads total_memory while the
 * traceback is freed. */
static PyObject *
Viterbi_release_memory(Viterbi *self, PyObject *Py_UNUSED(ignored))
{
    PyObject *ret = NULL;
    int err;

    if (Viterbi_check_state(self) != 0) {
        goto out;
    }
    err = tsls_viterbi_release_memory(self->viterbi);
    if (err != 0) {
        handle_library_error(err);
        goto out;
    }
    ret = Py_BuildValue("");
out:
    return ret;
}

static PyObject *
Viterbi_get_total_memory(Viterbi *self, void *closure)
{
    PyObject *ret = NULL;
    unsigned long val;

    if (Viterbi_check_state(self) != 0) {
        goto out;
    }

#if defined(TSLS_NO_ATOMICS)
    /* Without atomics, return an obviously wrong value */
    val = (unsigned long) PY_SSIZE_T_MAX;
#else
    val = tsls_viterbi_get_total_memory(self->viterbi);
#endif
    ret = Py_BuildValue("k", val);

out:
    return ret;
}

static PyGetSetDef Viterbi_getsetters[] = {
    { "total_memory", (getter) Viterbi_get_total_memory, NULL,
        "The memory held for the traceback, in bytes." },
    { NULL } /* Sentinel */
};

static PyMethodDef Viterbi_methods[] = {
    { "run", (PyCFunction) Viterbi_run, METH_VARARGS | METH_KEYWORDS,
        "Runs the Viterbi algorithm and returns a most likely path for the "
        "haplotype, the haplotype it gives and the statistics of the run." },
    { "run_matrix", (PyCFunction) Viterbi_run_matrix, METH_VARARGS | METH_KEYWORDS,
        "Runs the Viterbi algorithm and also returns the compressed matrix of "
        "normalised values and recombination flags." },
    { "_release_memory", (PyCFunction) Viterbi_release_memory, METH_NOARGS,
        "Frees the memory of the traceback. The Viterbi must not be running." },
    { NULL } /* Sentinel */
};

static PyTypeObject ViterbiType = {
    // clang-format off
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_tsls.Viterbi",
    .tp_basicsize = sizeof(Viterbi),
    .tp_dealloc = (destructor) Viterbi_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "Viterbi objects",
    .tp_methods = Viterbi_methods,
    .tp_getset = Viterbi_getsetters,
    .tp_init = (initproc) Viterbi_init,
    .tp_new = PyType_GenericNew,
    // clang-format on
};

/*===================================================================
 * LogLikelihood
 *===================================================================
 */

static PyObject *
LogLikelihood_run(LogLikelihood *self, PyObject *args, PyObject *kwds)
{
    static char *kwlist[]
        = { "haplotype", "recombination", "mismatch", "start", "end", NULL };
    PyObject *h, *r, *mu, *ret = NULL;
    run_inputs_t inputs = { NULL, NULL, NULL };
    int start, end, err;
    double value;
    if (LogLikelihood_check_state(self) != 0
        || !PyArg_ParseTupleAndKeywords(
            args, kwds, "OOOii", kwlist, &h, &r, &mu, &start, &end)
        || run_inputs_parse(&inputs, self->index->index, h, r, mu, "haplotype") != 0) {
        goto out;
    }
    Py_BEGIN_ALLOW_THREADS
    err = tsls_log_likelihood_run(self->log_likelihood, PyArray_DATA(inputs.haplotype),
        PyArray_DATA(inputs.recombination), PyArray_DATA(inputs.mismatch), start, end,
        &value);
    Py_END_ALLOW_THREADS
    if (err != 0) {
        handle_library_error(err);
        goto out;
    }
    ret = PyFloat_FromDouble(value);
out:
    run_inputs_free(&inputs);
    return ret;
}

static PyMethodDef LogLikelihood_methods[]
    = { { "run", (PyCFunction) LogLikelihood_run, METH_VARARGS | METH_KEYWORDS,
            "Compute the haploid log likelihood." },
          { NULL } };

static PyTypeObject LogLikelihoodType = {
    // clang-format off
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_tsls.LogLikelihood",
    .tp_basicsize = sizeof(LogLikelihood),
    .tp_dealloc = (destructor) LogLikelihood_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "LogLikelihood objects",
    .tp_methods = LogLikelihood_methods,
    .tp_init = (initproc) LogLikelihood_init,
    .tp_new = PyType_GenericNew,
    // clang-format on
};

/*===================================================================
 * PathSampler
 *===================================================================
 */

/* Returns (path_length, left, right, parent, matched_haplotype,
 * log_likelihood). */
static PyObject *
PathSampler_run(PathSampler *self, PyObject *args, PyObject *kwds)
{
    int err;
    PyObject *ret = NULL;
    static char *kwlist[]
        = { "haplotype", "recombination", "mismatch", "start", "end", "seed", NULL };
    PyObject *seed = Py_None;
    PyObject *haplotype = NULL;
    PyObject *recombination = NULL;
    PyObject *mismatch = NULL;
    run_inputs_t inputs = { NULL, NULL, NULL };
    path_arrays_t path = { NULL, NULL, NULL, NULL };
    const tsls_index_t *index;
    uint64_t seed_value;
    double log_likelihood;
    size_t num_edges;
    int start, end;

    if (PathSampler_check_state(self) != 0) {
        goto out;
    }
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOii|$O", kwlist, &haplotype,
            &recombination, &mismatch, &start, &end, &seed)) {
        goto out;
    }
    if (seed == Py_None) {
        PyErr_SetString(PyExc_TypeError, "run requires an integer seed");
        goto out;
    }
    if (parse_seed(seed, &seed_value) != 0) {
        goto out;
    }
    index = self->index->index;
    if (run_inputs_parse(&inputs, index, haplotype, recombination, mismatch, "haplotype")
        != 0) {
        goto out;
    }
    if (path_arrays_alloc(&path, index->num_sites) != 0) {
        goto out;
    }
    Py_BEGIN_ALLOW_THREADS
    err = tsls_path_sampler_run(self->path_sampler, PyArray_DATA(inputs.haplotype),
        PyArray_DATA(inputs.recombination), PyArray_DATA(inputs.mismatch), seed_value,
        (tsk_id_t) start, (tsk_id_t) end, PyArray_DATA(path.match), &num_edges,
        PyArray_DATA(path.left), PyArray_DATA(path.right), PyArray_DATA(path.parent),
        &log_likelihood);
    Py_END_ALLOW_THREADS
    if (err != 0) {
        handle_library_error(err);
        goto out;
    }
    ret = Py_BuildValue("(kOOOOd)", (unsigned long) num_edges, path.left, path.right,
        path.parent, path.match, log_likelihood);
out:
    run_inputs_free(&inputs);
    path_arrays_free(&path);
    return ret;
}

static PyMethodDef PathSampler_methods[] = {
    { "run", (PyCFunction) PathSampler_run, METH_VARARGS | METH_KEYWORDS,
        "Draws a copying path from its posterior distribution given the "
        "haplotype." },
    { NULL } /* Sentinel */
};

static PyTypeObject PathSamplerType = {
    // clang-format off
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_tsls.PathSampler",
    .tp_basicsize = sizeof(PathSampler),
    .tp_dealloc = (destructor) PathSampler_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "PathSampler objects",
    .tp_methods = PathSampler_methods,
    .tp_init = (initproc) PathSampler_init,
    .tp_new = PyType_GenericNew,
    // clang-format on
};

/*===================================================================
 * Forward and Backward
 *===================================================================
 */

/* Each returns the compressed matrix as a tuple of flat arrays
 * (normalisation_factor, offsets, nodes, values), where the values at site
 * j are values[offsets[j]: offsets[j + 1]] and similarly for nodes. */

static PyObject *
Forward_run(Forward *self, PyObject *args, PyObject *kwds)
{
    int err;
    PyObject *ret = NULL;
    static char *kwlist[] = { "haplotype", "recombination", "mismatch", NULL };
    PyObject *haplotype = NULL;
    PyObject *recombination = NULL;
    PyObject *mismatch = NULL;
    run_inputs_t inputs = { NULL, NULL, NULL };
    const tsls_index_t *index;
    tsls_compressed_matrix_t cm;
    bool cm_allocated = false;

    if (Forward_check_state(self) != 0) {
        goto out;
    }
    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OOO", kwlist, &haplotype, &recombination, &mismatch)) {
        goto out;
    }
    index = self->index->index;
    if (run_inputs_parse(&inputs, index, haplotype, recombination, mismatch, "haplotype")
        != 0) {
        goto out;
    }
    cm_allocated = true;
    if (compressed_matrix_alloc(&cm, index) != 0) {
        goto out;
    }
    Py_BEGIN_ALLOW_THREADS
    err = tsls_forward_run(self->forward, PyArray_DATA(inputs.haplotype),
        PyArray_DATA(inputs.recombination), PyArray_DATA(inputs.mismatch), &cm);
    Py_END_ALLOW_THREADS
    if (err != 0) {
        handle_library_error(err);
        goto out;
    }
    ret = compressed_matrix_to_tuple(&cm, false);
out:
    if (cm_allocated) {
        tsls_compressed_matrix_free(&cm);
    }
    run_inputs_free(&inputs);
    return ret;
}

static PyMethodDef Forward_methods[] = {
    { "run", (PyCFunction) Forward_run, METH_VARARGS | METH_KEYWORDS,
        "Runs the forward algorithm and returns the compressed matrix arrays." },
    { NULL } /* Sentinel */
};

static PyTypeObject ForwardType = {
    // clang-format off
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_tsls.Forward",
    .tp_basicsize = sizeof(Forward),
    .tp_dealloc = (destructor) Forward_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "Forward objects",
    .tp_methods = Forward_methods,
    .tp_init = (initproc) Forward_init,
    .tp_new = PyType_GenericNew,
    // clang-format on
};

static PyObject *
Backward_run(Backward *self, PyObject *args, PyObject *kwds)
{
    int err;
    PyObject *ret = NULL;
    static char *kwlist[]
        = { "haplotype", "recombination", "mismatch", "normalisation_factor", NULL };
    PyObject *haplotype = NULL;
    PyObject *recombination = NULL;
    PyObject *mismatch = NULL;
    PyObject *forward_norm = NULL;
    PyArrayObject *forward_norm_array = NULL;
    run_inputs_t inputs = { NULL, NULL, NULL };
    const tsls_index_t *index;
    tsls_compressed_matrix_t cm;
    bool cm_allocated = false;

    if (Backward_check_state(self) != 0) {
        goto out;
    }
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "OOOO", kwlist, &haplotype,
            &recombination, &mismatch, &forward_norm)) {
        goto out;
    }
    index = self->index->index;
    if (run_inputs_parse(&inputs, index, haplotype, recombination, mismatch, "haplotype")
        != 0) {
        goto out;
    }
    forward_norm_array = (PyArrayObject *) PyArray_FROMANY(
        forward_norm, NPY_FLOAT64, 1, 1, NPY_ARRAY_IN_ARRAY);
    if (forward_norm_array == NULL) {
        goto out;
    }
    if (PyArray_DIM(forward_norm_array, 0) != (npy_intp) index->num_sites) {
        PyErr_SetString(
            PyExc_ValueError, "normalisation_factor must have length num_sites");
        goto out;
    }
    cm_allocated = true;
    if (compressed_matrix_alloc(&cm, index) != 0) {
        goto out;
    }
    Py_BEGIN_ALLOW_THREADS
    err = tsls_backward_run(self->backward, PyArray_DATA(inputs.haplotype),
        PyArray_DATA(inputs.recombination), PyArray_DATA(inputs.mismatch),
        PyArray_DATA(forward_norm_array), &cm);
    Py_END_ALLOW_THREADS
    if (err != 0) {
        handle_library_error(err);
        goto out;
    }
    ret = compressed_matrix_to_tuple(&cm, false);
out:
    if (cm_allocated) {
        tsls_compressed_matrix_free(&cm);
    }
    run_inputs_free(&inputs);
    Py_XDECREF(forward_norm_array);
    return ret;
}

static PyMethodDef Backward_methods[] = {
    { "run", (PyCFunction) Backward_run, METH_VARARGS | METH_KEYWORDS,
        "Runs the backward algorithm with the normalisation factors of a "
        "forward run and returns the compressed matrix arrays." },
    { NULL } /* Sentinel */
};

static PyTypeObject BackwardType = {
    // clang-format off
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_tsls.Backward",
    .tp_basicsize = sizeof(Backward),
    .tp_dealloc = (destructor) Backward_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "Backward objects",
    .tp_methods = Backward_methods,
    .tp_init = (initproc) Backward_init,
    .tp_new = PyType_GenericNew,
    // clang-format on
};

/*===================================================================
 * AlleleProbabilities
 *===================================================================
 */

/* The state of the two passes that give the probability of each allele at
 * each site of a haplotype. */

/* Returns (probabilities, normalisation_factor): probabilities[j, a] is
 * the probability that site j was copied from a node with allele a, given
 * the haplotype, with a column for each allele of the site with the most
 * alleles, and normalisation_factor is that of the forward algorithm. */
static PyObject *
AlleleProbabilities_run(AlleleProbabilities *self, PyObject *args, PyObject *kwds)
{
    int err;
    PyObject *ret = NULL;
    static char *kwlist[] = { "haplotype", "recombination", "mismatch", NULL };
    PyObject *haplotype = NULL;
    PyObject *recombination = NULL;
    PyObject *mismatch = NULL;
    run_inputs_t inputs = { NULL, NULL, NULL };
    PyArrayObject *probabilities = NULL;
    PyArrayObject *normalisation_factor = NULL;
    const tsls_index_t *index;
    tsk_size_t num_alleles = 0;
    npy_intp dims[2];
    size_t j;

    if (AlleleProbabilities_check_state(self) != 0) {
        goto out;
    }
    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OOO", kwlist, &haplotype, &recombination, &mismatch)) {
        goto out;
    }
    index = self->index->index;
    if (run_inputs_parse(&inputs, index, haplotype, recombination, mismatch, "haplotype")
        != 0) {
        goto out;
    }
    for (j = 0; j < index->num_sites; j++) {
        num_alleles = TSK_MAX(num_alleles, index->num_alleles[j]);
    }
    dims[0] = (npy_intp) index->num_sites;
    dims[1] = (npy_intp) num_alleles;
    probabilities = (PyArrayObject *) PyArray_ZEROS(2, dims, NPY_FLOAT64, 0);
    normalisation_factor = (PyArrayObject *) PyArray_ZEROS(1, dims, NPY_FLOAT64, 0);
    if (probabilities == NULL || normalisation_factor == NULL) {
        goto out;
    }

    Py_BEGIN_ALLOW_THREADS
    err = tsls_allele_probabilities_run(self->allele_probabilities,
        PyArray_DATA(inputs.haplotype), PyArray_DATA(inputs.recombination),
        PyArray_DATA(inputs.mismatch), num_alleles, PyArray_DATA(normalisation_factor),
        PyArray_DATA(probabilities));
    Py_END_ALLOW_THREADS
    if (err != 0) {
        handle_library_error(err);
        goto out;
    }
    ret = Py_BuildValue("OO", probabilities, normalisation_factor);
out:
    run_inputs_free(&inputs);
    Py_XDECREF(probabilities);
    Py_XDECREF(normalisation_factor);
    return ret;
}

static PyMethodDef AlleleProbabilities_methods[] = {
    { "run", (PyCFunction) AlleleProbabilities_run, METH_VARARGS | METH_KEYWORDS,
        "Returns the probability that each site was copied from a node with "
        "each allele, and the normalisation factors of the forward algorithm." },
    { NULL } /* Sentinel */
};

static PyTypeObject AlleleProbabilitiesType = {
    // clang-format off
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_tsls.AlleleProbabilities",
    .tp_basicsize = sizeof(AlleleProbabilities),
    .tp_dealloc = (destructor) AlleleProbabilities_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "AlleleProbabilities objects",
    .tp_methods = AlleleProbabilities_methods,
    .tp_init = (initproc) AlleleProbabilities_init,
    .tp_new = PyType_GenericNew,
    // clang-format on
};

/*===================================================================
 * Diploid
 *===================================================================*/

static PyObject *
Diploid_run(Diploid *self, PyObject *args, PyObject *kwds)
{
    static char *kwlist[] = { "genotypes", "recombination", "mismatch", "rank", NULL };
    PyObject *genotypes, *recombination, *mismatch, *ret = NULL;
    PyArrayObject *gp = NULL, *same = NULL, *norm = NULL;
    const tsls_index_t *index;
    run_inputs_t inputs = { NULL, NULL, NULL };
    npy_intp dims[2];
    int err, rank = 4;

    if (Diploid_check_state(self) != 0) {
        goto out;
    }
    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OOO|i", kwlist, &genotypes, &recombination, &mismatch, &rank)) {
        goto out;
    }
    index = self->index->index;
    if (run_inputs_parse(&inputs, index, genotypes, recombination, mismatch, "genotypes")
        != 0) {
        goto out;
    }
    dims[0] = (npy_intp) index->num_sites;
    dims[1] = 3;
    gp = (PyArrayObject *) PyArray_SimpleNew(2, dims, NPY_FLOAT64);
    same = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    norm = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    if (gp == NULL || same == NULL || norm == NULL) {
        goto out;
    }
    Py_BEGIN_ALLOW_THREADS
    err = tsls_diploid_run(self->diploid, PyArray_DATA(inputs.haplotype),
        PyArray_DATA(inputs.recombination), PyArray_DATA(inputs.mismatch), rank,
        PyArray_DATA(norm), PyArray_DATA(gp), PyArray_DATA(same));
    Py_END_ALLOW_THREADS
    if (err != 0) {
        handle_library_error(err);
        goto out;
    }
    ret = Py_BuildValue("OOO", gp, same, norm);
out:
    run_inputs_free(&inputs);
    Py_XDECREF(gp);
    Py_XDECREF(same);
    Py_XDECREF(norm);
    return ret;
}

static PyObject *
Diploid_phase_weights(Diploid *self, PyObject *args, PyObject *kwds)
{
    static char *kwlist[] = { "genotypes", "recombination", "mismatch", "rank", NULL };
    PyObject *genotypes, *recombination, *mismatch, *ret = NULL;
    PyArrayObject *terminal = NULL, *merges = NULL, *norm = NULL;
    const tsls_index_t *index;
    run_inputs_t inputs = { NULL, NULL, NULL };
    npy_intp dims[2];
    int err, rank = 4;

    if (Diploid_check_state(self) != 0) {
        goto out;
    }
    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OOO|i", kwlist, &genotypes, &recombination, &mismatch, &rank)) {
        goto out;
    }
    index = self->index->index;
    if (run_inputs_parse(&inputs, index, genotypes, recombination, mismatch, "genotypes")
        != 0) {
        goto out;
    }
    dims[0] = (npy_intp) index->num_sites;
    if (rank <= 0 || (rank & (rank - 1)) != 0) {
        PyErr_SetString(PyExc_ValueError, "rank must be a positive power of two");
        goto out;
    }
    norm = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    const tsls_allele_t *g = PyArray_DATA(inputs.haplotype);
    npy_intp width = 1, rows = 0;
    bool anchored = false;
    for (npy_intp j = 0; j < dims[0]; j++) {
        if (g[j] == 1) {
            if (anchored) {
                if (width < rank) {
                    width *= 2;
                } else {
                    rows++;
                }
            }
            anchored = true;
        }
    }
    dims[0] = width;
    terminal = (PyArrayObject *) PyArray_SimpleNew(1, dims, NPY_FLOAT64);
    dims[0] = rows;
    dims[1] = width;
    merges = (PyArrayObject *) PyArray_SimpleNew(2, dims, NPY_FLOAT64);
    if (terminal == NULL || merges == NULL || norm == NULL) {
        goto out;
    }
    Py_BEGIN_ALLOW_THREADS
    err = tsls_diploid_phase_weights(self->diploid, PyArray_DATA(inputs.haplotype),
        PyArray_DATA(inputs.recombination), PyArray_DATA(inputs.mismatch), rank,
        PyArray_DATA(norm), PyArray_DATA(terminal), PyArray_DATA(merges));
    Py_END_ALLOW_THREADS
    if (err != 0) {
        handle_library_error(err);
        goto out;
    }
    ret = Py_BuildValue("OOO", terminal, merges, norm);
out:
    run_inputs_free(&inputs);
    Py_XDECREF(terminal);
    Py_XDECREF(merges);
    Py_XDECREF(norm);
    return ret;
}

static PyMethodDef Diploid_methods[]
    = { { "_phase_weights", (PyCFunction) Diploid_phase_weights,
            METH_VARARGS | METH_KEYWORDS,
            "Terminal phase mass and conditional merge probabilities." },
          { "run", (PyCFunction) Diploid_run, METH_VARARGS | METH_KEYWORDS,
              "Return genotype probabilities, phase links and normalisation factors." },
          { NULL } };

static PyTypeObject DiploidType = {
    // clang-format off
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_tsls.Diploid",
    .tp_basicsize = sizeof(Diploid),
    .tp_dealloc = (destructor) Diploid_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    .tp_doc = "Diploid objects",
    .tp_methods = Diploid_methods,
    .tp_init = (initproc) Diploid_init,
    .tp_new = PyType_GenericNew,
    // clang-format on
};

/*===================================================================
 * Module level code.
 *===================================================================
 */

static PyMethodDef tsls_methods[] = {
    { NULL } /* Sentinel */
};

/* Initialisation code supports Python 2.x and 3.x. The framework uses the
 * recommended structure from http://docs.python.org/howto/cporting.html.
 * I've ignored the point about storing state in globals, as the examples
 * from the Python documentation still use this idiom.
 */

#if PY_MAJOR_VERSION >= 3

static struct PyModuleDef tslsmodule
    = { PyModuleDef_HEAD_INIT, "_tsls", /* name of module */
          MODULE_DOC,                   /* module documentation, may be NULL */
          -1, tsls_methods, NULL, NULL, NULL, NULL };

#define INITERROR return NULL

PyObject *
PyInit__tsls(void)

#else
#define INITERROR return

void
init_tsls(void)
#endif
{
#if PY_MAJOR_VERSION >= 3
    PyObject *module = PyModule_Create(&tslsmodule);
#else
    PyObject *module = Py_InitModule3("_tsls", tsls_methods, MODULE_DOC);
#endif
    const struct {
        const char *name;
        PyTypeObject *type;
    } algorithm_types[] = {
        { "Viterbi", &ViterbiType },
        { "PathSampler", &PathSamplerType },
        { "LogLikelihood", &LogLikelihoodType },
        { "Forward", &ForwardType },
        { "Backward", &BackwardType },
        { "AlleleProbabilities", &AlleleProbabilitiesType },
        { "Diploid", &DiploidType },
    };
    size_t j;
    if (module == NULL) {
        INITERROR;
    }
    /* Initialise numpy */
    import_array();

    /* tskit_lwt_interface.h is included for its parsing of the dictionary
     * encoding of the tables. Its LightweightTableCollection class is not
     * part of this module: the reference stops the compiler from warning
     * that the function which adds it is not used. */
    (void) register_lwt_class;

    /* Index type */
    IndexType.tp_new = PyType_GenericNew;
    if (PyType_Ready(&IndexType) < 0) {
        INITERROR;
    }
    Py_INCREF(&IndexType);
    PyModule_AddObject(module, "Index", (PyObject *) &IndexType);

    /* The algorithms */
    for (j = 0; j < sizeof(algorithm_types) / sizeof(*algorithm_types); j++) {
        if (PyType_Ready(algorithm_types[j].type) < 0) {
            INITERROR;
        }
        Py_INCREF(algorithm_types[j].type);
        PyModule_AddObject(
            module, algorithm_types[j].name, (PyObject *) algorithm_types[j].type);
    }

    TslsLibraryError = PyErr_NewException("tsls.LibraryError", NULL, NULL);
    Py_INCREF(TslsLibraryError);
    PyModule_AddObject(module, "LibraryError", TslsLibraryError);

    TslsMatchImpossible = PyErr_NewException("tsls.MatchImpossible", NULL, NULL);
    Py_INCREF(TslsMatchImpossible);
    PyModule_AddObject(module, "MatchImpossible", TslsMatchImpossible);

    PyModule_AddIntConstant(module, "MISSING_DATA", TSLS_MISSING_DATA);
    PyModule_AddIntConstant(module, "MODEL_ALL_NODES", TSLS_MODEL_ALL_NODES);
    PyModule_AddIntConstant(module, "MODEL_TREE_NODES", TSLS_MODEL_TREE_NODES);
    PyModule_AddIntConstant(module, "MODEL_CONSERVING", TSLS_MODEL_CONSERVING);

#if PY_MAJOR_VERSION >= 3
    return module;
#endif
}
