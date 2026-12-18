"""
Tests for the low-level _tsls module.
"""

import numpy as np
import pytest
import tskit

import _tsls

TABLE_NAMES = [
    "individuals",
    "nodes",
    "edges",
    "migrations",
    "sites",
    "mutations",
    "populations",
    "provenances",
]


def example_ts():
    # 2.00┊    6    ┊
    #     ┊  ┏━┻━┓  ┊
    # 1.00┊  4   5  ┊
    #     ┊ ┏┻┓ ┏┻┓ ┊
    # 0.00┊ 0 1 2 3 ┊
    #     0         8
    tables = tskit.Tree.generate_balanced(4, span=8).tree_sequence.dump_tables()
    tables.sites.add_row(position=1, ancestral_state="A")
    tables.sites.add_row(position=3, ancestral_state="G")
    tables.sites.add_row(position=5, ancestral_state="A")
    tables.mutations.add_row(site=0, node=0, derived_state="T")
    # A mutation with a parent
    tables.mutations.add_row(site=1, node=4, derived_state="C")
    tables.mutations.add_row(site=1, node=1, derived_state="T")
    tables.mutations.add_row(site=2, node=5, derived_state="C")
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def disjoint_trees_ts():
    # Two trees with no nodes in common
    #
    # 1.00┊  2  ┊  5  ┊
    #     ┊ ┏┻┓ ┊ ┏┻┓ ┊
    # 0.00┊ 0 1 ┊ 3 4 ┊
    #     0     5    10
    tables = tskit.TableCollection(sequence_length=10)
    for time in [0, 0, 1, 0, 0, 1]:
        tables.nodes.add_row(flags=tskit.NODE_IS_SAMPLE if time == 0 else 0, time=time)
    for left, right, parent, child in [
        (0, 5, 2, 0),
        (0, 5, 2, 1),
        (5, 10, 5, 3),
        (5, 10, 5, 4),
    ]:
        tables.edges.add_row(left, right, parent, child)
    tables.sites.add_row(position=2, ancestral_state="A")
    tables.sites.add_row(position=7, ancestral_state="A")
    tables.mutations.add_row(site=0, node=0, derived_state="T")
    tables.mutations.add_row(site=1, node=3, derived_state="T")
    tables.sort()
    tables.build_index()
    tables.compute_mutation_parents()
    return tables.tree_sequence()


def tables_dict(ts):
    """
    Return the dictionary encoding of all the tables of the tree sequence,
    as tskit makes it. The arrays are copies.
    """
    return ts.dump_tables().asdict()


def viterbi(index, h):
    """
    Return the (left, right, parent, matched) tuple for the Viterbi path
    of the haplotype in a new Viterbi for the index.
    """
    m = len(index.num_alleles)
    rate = np.full(m, 0.01)
    result = _tsls.Viterbi(index).run(np.array(h, dtype=np.int8), rate, rate, 0, m)
    path_length, left, right, parent, matched = result[:5]
    return left[:path_length], right[:path_length], parent[:path_length], matched


def assert_indexes_equal(index1, index2):
    np.testing.assert_array_equal(index1.num_alleles, index2.num_alleles)
    for h in [[0, 0, 0], [1, 1, 0], [0, 2, 0], [0, 0, 1]]:
        for a, b in zip(viterbi(index1, h), viterbi(index2, h)):
            np.testing.assert_array_equal(a, b)


class TestIndex:
    """
    Tests for the Index C Python interface.
    """

    def test_properties(self):
        ts = example_ts()
        index = _tsls.Index(tables_dict(ts))
        num_alleles = index.num_alleles
        assert num_alleles.dtype == np.int64
        assert list(num_alleles) == [2, 3, 2]
        num_tree_nodes = index.num_tree_nodes
        assert num_tree_nodes.dtype == np.int64
        assert list(num_tree_nodes) == [7, 7, 7]

    def test_num_tree_nodes_changes(self):
        # Each tree has three of the six nodes
        index = _tsls.Index(tables_dict(disjoint_trees_ts()))
        assert list(index.num_tree_nodes) == [3, 3]

    def test_path(self):
        index = _tsls.Index(tables_dict(example_ts()))
        # The haplotype of node 1
        left, right, parent, matched = viterbi(index, [0, 2, 0])
        assert list(left) == [0]
        assert list(right) == [8]
        assert list(parent) == [1]
        assert list(matched) == [0, 2, 0]

    def test_no_arguments(self):
        with pytest.raises(TypeError):
            _tsls.Index()

    @pytest.mark.parametrize(
        "tables", [None, 1, "tables", [], (), tskit.TableCollection(1)]
    )
    def test_tables_not_a_dict(self, tables):
        with pytest.raises(TypeError):
            _tsls.Index(tables)

    def test_empty_dict(self):
        with pytest.raises(TypeError, match="sequence_length"):
            _tsls.Index({})

    def test_no_sequence_length(self):
        tables = tables_dict(example_ts())
        del tables["sequence_length"]
        with pytest.raises(TypeError, match="sequence_length"):
            _tsls.Index(tables)

    @pytest.mark.parametrize("name", TABLE_NAMES)
    def test_no_table(self, name):
        tables = tables_dict(example_ts())
        del tables[name]
        with pytest.raises(TypeError, match=name):
            _tsls.Index(tables)

    @pytest.mark.parametrize("name", TABLE_NAMES)
    def test_table_not_a_dict(self, name):
        tables = tables_dict(example_ts())
        tables[name] = []
        with pytest.raises(TypeError, match=name):
            _tsls.Index(tables)

    @pytest.mark.parametrize(
        ("name", "column"),
        [
            ("nodes", "time"),
            ("edges", "left"),
            ("sites", "ancestral_state_offset"),
            ("mutations", "node"),
        ],
    )
    def test_no_column(self, name, column):
        tables = tables_dict(example_ts())
        del tables[name][column]
        with pytest.raises(TypeError, match=column):
            _tsls.Index(tables)

    def test_bad_column(self):
        tables = tables_dict(example_ts())
        tables["edges"]["left"] = tables["edges"]["left"][:-1]
        with pytest.raises(ValueError, match="dimensions"):
            _tsls.Index(tables)
        tables["edges"]["left"] = ["a", "b"]
        with pytest.raises(ValueError):
            _tsls.Index(tables)

    @pytest.mark.parametrize("sequence_length", [0, -1, np.nan])
    def test_bad_sequence_length(self, sequence_length):
        tables = tables_dict(example_ts())
        tables["sequence_length"] = sequence_length
        with pytest.raises(ValueError, match="[Ss]equence length"):
            _tsls.Index(tables)

    def test_not_a_tree_sequence(self):
        tables = tables_dict(example_ts())
        tables["edges"]["child"] = tables["edges"]["parent"]
        with pytest.raises(ValueError):
            _tsls.Index(tables)

    def test_bad_mutation_parents(self):
        # tskit checks the mutation parents when it builds a tree sequence
        tables = tables_dict(example_ts())
        assert np.any(tables["mutations"]["parent"] != tskit.NULL)
        tables["mutations"]["parent"][:] = tskit.NULL
        with pytest.raises(ValueError, match="parent"):
            _tsls.Index(tables)

    def test_no_indexes(self):
        # The indexes are built if they are not given
        tables = tables_dict(example_ts())
        index1 = _tsls.Index(tables)
        del tables["indexes"]
        index2 = _tsls.Index(tables)
        assert_indexes_equal(index1, index2)

    def test_optional_columns(self):
        # Metadata, the individual and population of a node and the time of
        # a mutation are optional, and make no difference
        tables = tables_dict(example_ts())
        index1 = _tsls.Index(tables)
        for name in ["nodes", "edges", "sites", "mutations"]:
            del tables[name]["metadata"]
            del tables[name]["metadata_offset"]
        del tables["nodes"]["individual"]
        del tables["nodes"]["population"]
        del tables["mutations"]["time"]
        del tables["time_units"]
        del tables["encoding_version"]
        index2 = _tsls.Index(tables)
        assert_indexes_equal(index1, index2)

    def test_tables_are_copied(self):
        # The Index does not refer to the arrays it was built from
        ts = example_ts()
        tables = tables_dict(ts)
        index1 = _tsls.Index(tables)
        for name in ["nodes", "edges", "sites", "mutations", "indexes"]:
            for array in tables[name].values():
                if isinstance(array, np.ndarray):
                    array[:] = 0
        del tables
        assert_indexes_equal(index1, _tsls.Index(tables_dict(ts)))

    def test_failed_init(self):
        # The Index is not initialised after an error in the tables
        tables = tables_dict(example_ts())
        tables["edges"]["child"] = tables["edges"]["parent"]
        index = _tsls.Index.__new__(_tsls.Index)
        with pytest.raises(ValueError):
            index.__init__(tables)
        with pytest.raises(SystemError, match="not initialised"):
            _ = index.num_alleles
        with pytest.raises(SystemError, match="not initialised"):
            _ = index.num_tree_nodes

    def test_uninitialised(self):
        index = _tsls.Index.__new__(_tsls.Index)
        with pytest.raises(SystemError, match="not initialised"):
            _ = index.num_alleles
        with pytest.raises(SystemError, match="not initialised"):
            _ = index.num_tree_nodes
        for cls in TYPES:
            with pytest.raises(SystemError, match="Index not initialised"):
                cls(index)

    def test_alleles(self):
        tables = tables_dict(example_ts())
        alleles = ["A", "T", "A", "C", "G", "T", "C", "A"]
        index = _tsls.Index(tables, alleles=alleles, num_alleles=[2, 4, 2])
        assert list(index.num_alleles) == [2, 4, 2]
        # The haplotype of node 1: A, T and A in the lists of their sites
        _, _, parent, matched = viterbi(index, [0, 3, 1])
        assert list(parent) == [1]
        assert list(matched) == [0, 3, 1]

    def test_alleles_sequences(self):
        # The alleles are any sequence of strings, and num_alleles a
        # sequence of integers or an array that is cast to uint64 without
        # loss
        tables = tables_dict(example_ts())
        alleles = ["A", "T", "A", "C", "G", "T", "C", "A"]
        expected = _tsls.Index(tables, alleles=alleles, num_alleles=[2, 4, 2])
        for alleles_arg, num_alleles_arg in [
            (tuple(alleles), (2, 4, 2)),
            (np.array(alleles), np.array([2, 4, 2], dtype=np.uint64)),
            (np.array(alleles, dtype=object), np.array([2, 4, 2], dtype=np.uint8)),
            (iter(alleles), [2, 4, 2]),
        ]:
            index = _tsls.Index(tables, alleles=alleles_arg, num_alleles=num_alleles_arg)
            assert_indexes_equal(index, expected)
        for dtype in [np.int8, np.int64, np.float64]:
            with pytest.raises(TypeError, match="Cannot cast"):
                _tsls.Index(
                    tables, alleles=alleles, num_alleles=np.array([2, 4, 2], dtype=dtype)
                )

    def test_alleles_without_num_alleles(self):
        tables = tables_dict(example_ts())
        with pytest.raises(ValueError, match="specified together"):
            _tsls.Index(tables, alleles=["A", "C", "G", "T"])
        with pytest.raises(ValueError, match="specified together"):
            _tsls.Index(tables, num_alleles=[2, 2, 2])

    def test_bad_alleles(self):
        tables = tables_dict(example_ts())
        alleles = ["A", "C", "G", "T"] * 3
        with pytest.raises(TypeError, match="sequence"):
            _tsls.Index(tables, alleles=1, num_alleles=[4, 4, 4])
        with pytest.raises(ValueError, match="one entry for each site"):
            _tsls.Index(tables, alleles=alleles, num_alleles=[4, 4])
        with pytest.raises(ValueError):
            _tsls.Index(tables, alleles=alleles, num_alleles=[[4, 4, 4]])
        with pytest.raises(ValueError, match="sum of num_alleles"):
            _tsls.Index(tables, alleles=alleles, num_alleles=[4, 4, 3])
        with pytest.raises(TypeError):
            _tsls.Index(tables, alleles=[b"A"] * 12, num_alleles=[4, 4, 4])

    def test_unknown_allele(self):
        # An ancestral or derived state that is not in the list of its site
        tables = tables_dict(example_ts())
        with pytest.raises(ValueError, match="not in its site.s list"):
            _tsls.Index(tables, alleles=["A", "C"] * 3, num_alleles=[2, 2, 2])

    def test_duplicate_allele(self):
        tables = tables_dict(example_ts())
        alleles = ["A", "T", "A", "C", "G", "T", "T", "C", "A"]
        with pytest.raises(ValueError, match="unique"):
            _tsls.Index(tables, alleles=alleles, num_alleles=[2, 5, 2])

    def test_too_many_alleles(self):
        tables = tables_dict(example_ts())
        many = ["A", "C", "G", "T"] + [f"x{j}" for j in range(124)]
        assert len(many) == 128
        with pytest.raises(ValueError, match="Too many"):
            _tsls.Index(
                tables, alleles=["A", "T", *many, "C", "A"], num_alleles=[2, 128, 2]
            )
        index = _tsls.Index(
            tables, alleles=["A", "T", *many[:-1], "C", "A"], num_alleles=[2, 127, 2]
        )
        assert list(index.num_alleles) == [2, 127, 2]


ACGT = ["A", "C", "G", "T"]
# The haplotypes of nodes in example_ts, with the alleles numbered as tskit
# does and by their index in ACGT. Every node is a state of the HMM, and
# nodes 2 and 3 have the haplotype of node 5.
NODE_HAPLOTYPES = {0: [1, 1, 0], 1: [0, 2, 0], 5: [0, 0, 1]}
ACGT_NODE_HAPLOTYPES = {0: [3, 1, 0], 1: [0, 3, 0], 5: [0, 2, 1]}
SAME_HAPLOTYPE = {0: (0,), 1: (1,), 5: (2, 3, 5)}
ALL_NODE_HAPLOTYPES = [
    [1, 1, 0],
    [0, 2, 0],
    [0, 0, 1],
    [0, 0, 1],
    [0, 1, 0],
    [0, 0, 1],
    [0, 0, 0],
]
NUM_SITES = 3
NUM_NODES = 7
RATE = np.full(NUM_SITES, 0.01)


def example_index():
    return _tsls.Index(tables_dict(example_ts()))


def acgt_index():
    """
    Return the Index for example_ts in which the alleles of every site are
    ACGT, so that a haplotype can have an allele that no node has.
    """
    return _tsls.Index(
        tables_dict(example_ts()),
        alleles=ACGT * NUM_SITES,
        num_alleles=[len(ACGT)] * NUM_SITES,
    )


def isolated_node_index():
    """
    Return the Index for example_ts with one more node, which is in no
    tree.
    """
    tables = example_ts().dump_tables()
    tables.nodes.add_row(time=0)
    return _tsls.Index(tables_dict(tables.tree_sequence()))


# The likelihood models, and the number of nodes that a recombination
# chooses among in each for isolated_node_index
MODEL_NUM_NODES = [
    (_tsls.MODEL_ALL_NODES, NUM_NODES + 1),
    (_tsls.MODEL_TREE_NODES, NUM_NODES),
    (_tsls.MODEL_CONSERVING, NUM_NODES),
]
BAD_MODELS = [-1, 3, 100]


def haplotype(values):
    return np.array(values, dtype=np.int8)


def certain_recombination():
    """
    Return the (h, recombination, mismatch) tuple of a haplotype with no
    alleles and the rates of a certain recombination and of no mismatch.
    The normalisation factor of each site in the forward algorithm is then
    the proportion of the nodes that a recombination chooses among that are
    in the tree (see certain_recombination_norm).
    """
    h = haplotype([_tsls.MISSING_DATA] * NUM_SITES)
    return h, np.ones(NUM_SITES), np.zeros(NUM_SITES)


def certain_recombination_norm(num_nodes):
    """
    Return the normalisation factors of the forward algorithm for
    certain_recombination when NUM_NODES nodes are in the tree at every
    site, of the num_nodes that a recombination chooses among. The first
    site has the factor twice: for the start, which is uniform over the
    same nodes, and for the recombination into the site.
    """
    norm = np.full(NUM_SITES, NUM_NODES / num_nodes)
    norm[0] *= NUM_NODES / num_nodes
    return norm


# The methods that run an algorithm on a haplotype, by the names that the
# tests give them: the type and the name of its method
ALGORITHMS = {
    "viterbi": (_tsls.Viterbi, "run"),
    "viterbi_matrix": (_tsls.Viterbi, "run_matrix"),
    "path_sampler": (_tsls.PathSampler, "run"),
    "forward": (_tsls.Forward, "run"),
    "backward": (_tsls.Backward, "run"),
}
METHODS = list(ALGORITHMS)
VITERBI_METHODS = ["viterbi", "viterbi_matrix"]
# The methods that take a range of sites and return a path
PATH_METHODS = ["viterbi", "viterbi_matrix", "path_sampler"]
MATRIX_METHODS = ["forward", "backward"]
# The types whose state can be checked as they run, and all the types
CHECKED_TYPES = [_tsls.Viterbi, _tsls.PathSampler, _tsls.Forward, _tsls.Backward]
TYPES = [*CHECKED_TYPES, _tsls.AlleleProbabilities]
# The statistics that a Viterbi run returns, in order
STATISTICS = [
    "mean_traceback_size",
    "mean_num_values",
    "max_num_values",
    "mean_num_updated",
    "mean_delta_size",
    "num_sparse_sites",
]


def make_method(index, method, **kwargs):
    """
    Return the specified method of a new object for the index.
    """
    cls, name = ALGORITHMS[method]
    return getattr(cls(index, **kwargs), name)


def forward_norm():
    """
    Return the normalisation factors of the forward algorithm for the
    haplotype of node 1 in example_index.
    """
    forward = _tsls.Forward(example_index())
    return forward.run(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE)[0]


def run_method(run, method, h, recombination=RATE, mismatch=RATE, **kwargs):
    """
    Run the method, as make_method returns it, on the haplotype over all
    the sites, with the arguments that the method takes.
    """
    args = [h, recombination, mismatch]
    if method in PATH_METHODS:
        args.extend([0, NUM_SITES])
        if method == "path_sampler":
            kwargs.setdefault("seed", 1)
    elif method == "backward":
        args.append(forward_norm())
    return run(*args, **kwargs)


def run_object(algorithm, h, recombination=RATE, mismatch=RATE):
    """
    Run an object of any of TYPES on the haplotype over all the sites.
    """
    for method, (cls, name) in ALGORITHMS.items():
        if isinstance(algorithm, cls):
            run = getattr(algorithm, name)
            return run_method(run, method, h, recombination, mismatch)
    return algorithm.run(h, recombination, mismatch)


def assert_results_equal(result, expected):
    """
    Check that two results of a run are equal: tuples of numbers, arrays
    and tuples of these.
    """
    assert len(result) == len(expected)
    if isinstance(result[0], int):
        # A path, in arrays with room for a segment for each site: those of
        # a PathSampler, or those of a Viterbi, which has left_min and left_max
        assert result[0] == expected[0]
        arrays = [1, 2, 3] if len(result) == 6 else [1, 2, 3, 5, 6]
        result, expected = (
            [x[: r[0]] if j in arrays else x for j, x in enumerate(r)]
            for r in (result, expected)
        )
    for a, b in zip(result, expected):
        if isinstance(a, tuple):
            assert_results_equal(a, b)
        else:
            np.testing.assert_array_equal(a, b)


def assert_compressed_matrix(matrix, *, with_flags):
    """
    Check the arrays of a compressed matrix: (normalisation_factor,
    offsets, nodes, values) and, for Viterbi, the flags.
    """
    assert isinstance(matrix, tuple)
    assert len(matrix) == (5 if with_flags else 4)
    norm, offsets, nodes, values = matrix[:4]
    assert norm.dtype == np.float64
    assert norm.shape == (NUM_SITES,)
    assert offsets.dtype == np.uint64
    assert offsets.shape == (NUM_SITES + 1,)
    assert offsets[0] == 0
    assert np.all(np.diff(offsets.astype(np.int64)) > 0)
    total = int(offsets[-1])
    assert nodes.dtype == np.int32
    assert nodes.shape == (total,)
    assert np.all((nodes >= 0) & (nodes < NUM_NODES))
    assert values.dtype == np.float64
    assert values.shape == (total,)
    assert np.all(values >= 0)
    if with_flags:
        flags = matrix[4]
        assert flags.dtype == np.int8
        assert flags.shape == (total,)
        assert np.all((flags == 0) | (flags == 1))


class TestAlgorithms:
    """
    Tests for what the types of the algorithms share in the C Python
    interface: their constructors, and the haplotype and rates of a run.
    """

    @pytest.mark.parametrize("cls", TYPES)
    def test_no_arguments(self, cls):
        with pytest.raises(TypeError):
            cls()

    @pytest.mark.parametrize("cls", TYPES)
    @pytest.mark.parametrize("index", [None, 1, "index", {}, tskit.TableCollection(1)])
    def test_index_not_an_index(self, cls, index):
        with pytest.raises(TypeError):
            cls(index)

    @pytest.mark.parametrize("cls", TYPES)
    def test_tables_not_an_index(self, cls):
        with pytest.raises(TypeError):
            cls(tables_dict(example_ts()))

    @pytest.mark.parametrize("cls", TYPES)
    def test_index_keyword(self, cls):
        h = haplotype(NODE_HAPLOTYPES[1])
        result = run_object(cls(index=example_index()), h)
        assert_results_equal(result, run_object(cls(example_index()), h))

    @pytest.mark.parametrize("cls", TYPES)
    @pytest.mark.parametrize(
        "name", ["num_threads", "sparse", "count_distinct", "sparse_min_sites"]
    )
    def test_unknown_keyword(self, cls, name):
        with pytest.raises(TypeError):
            cls(example_index(), **{name: 1})

    def test_allele_probabilities_no_extended_checks(self):
        with pytest.raises(TypeError):
            _tsls.AlleleProbabilities(example_index(), extended_checks=1)

    @pytest.mark.parametrize("cls", CHECKED_TYPES)
    def test_bad_extended_checks_type(self, cls):
        for bad_value in ["x", None, 1.5, []]:
            with pytest.raises(TypeError):
                cls(example_index(), extended_checks=bad_value)

    @pytest.mark.parametrize("cls", CHECKED_TYPES)
    @pytest.mark.parametrize("extended_checks", [0, 1, False, True])
    def test_extended_checks(self, cls, extended_checks):
        # The checks make no difference to the results
        index = example_index()
        algorithm = cls(index, extended_checks=extended_checks)
        for h in NODE_HAPLOTYPES.values():
            result = run_object(algorithm, haplotype(h))
            assert_results_equal(result, run_object(cls(index), haplotype(h)))

    @pytest.mark.parametrize("cls", CHECKED_TYPES)
    def test_positional_arguments(self, cls):
        # The index, extended_checks and the model
        h, recombination, mismatch = certain_recombination()
        index = isolated_node_index()
        result = run_object(
            cls(index, 1, _tsls.MODEL_TREE_NODES), h, recombination, mismatch
        )
        expected = run_object(
            cls(index, model=_tsls.MODEL_TREE_NODES), h, recombination, mismatch
        )
        assert_results_equal(result, expected)
        with pytest.raises(TypeError):
            cls(index, 1, _tsls.MODEL_TREE_NODES, 0)

    def test_allele_probabilities_positional_arguments(self):
        h, recombination, mismatch = certain_recombination()
        index = isolated_node_index()
        allele_probabilities = _tsls.AlleleProbabilities(index, _tsls.MODEL_TREE_NODES)
        norm = allele_probabilities.run(h, recombination, mismatch)[1]
        np.testing.assert_allclose(norm, certain_recombination_norm(NUM_NODES))
        with pytest.raises(TypeError):
            _tsls.AlleleProbabilities(index, _tsls.MODEL_TREE_NODES, 0)

    @pytest.mark.parametrize("cls", TYPES)
    @pytest.mark.parametrize(("model", "num_nodes"), MODEL_NUM_NODES)
    def test_model(self, cls, model, num_nodes):
        # With a certain recombination, each algorithm shows the number of
        # nodes that a recombination chooses among
        index = isolated_node_index()
        assert list(index.num_tree_nodes) == [NUM_NODES] * NUM_SITES
        h, recombination, mismatch = certain_recombination()
        algorithm = cls(index, model=model)
        expected = certain_recombination_norm(num_nodes)
        if cls is _tsls.Viterbi:
            # The largest value at a site is that of one node
            result = algorithm.run_matrix(h, recombination, mismatch, 0, NUM_SITES)
            np.testing.assert_allclose(result[8][0], expected / NUM_NODES)
        elif cls is _tsls.PathSampler:
            result = algorithm.run(h, recombination, mismatch, 0, NUM_SITES, seed=1)
            np.testing.assert_allclose(result[5], np.sum(np.log(expected)), atol=1e-12)
        elif cls is _tsls.Forward:
            norm = algorithm.run(h, recombination, mismatch)[0]
            np.testing.assert_allclose(norm, expected)
        elif cls is _tsls.Backward:
            # Unscaled, the value of each node at a site is the probability
            # of staying in the trees at the sites after it
            norm, offsets, nodes, values = algorithm.run(
                h, recombination, mismatch, np.ones(NUM_SITES)
            )
            for j in range(NUM_SITES):
                np.testing.assert_allclose(
                    values[offsets[j] : offsets[j + 1]],
                    (NUM_NODES / num_nodes) ** (NUM_SITES - 1 - j),
                )
        else:
            norm = algorithm.run(h, recombination, mismatch)[1]
            np.testing.assert_allclose(norm, expected)

    @pytest.mark.parametrize("cls", TYPES)
    def test_default_model(self, cls):
        index = isolated_node_index()
        h, recombination, mismatch = certain_recombination()
        results = [
            run_object(algorithm, h, recombination, mismatch)
            for algorithm in [cls(index), cls(index, model=_tsls.MODEL_ALL_NODES)]
        ]
        assert_results_equal(results[0], results[1])

    @pytest.mark.parametrize("cls", TYPES)
    @pytest.mark.parametrize("model", BAD_MODELS)
    def test_bad_model(self, cls, model):
        with pytest.raises(ValueError, match="Bad parameter value"):
            cls(example_index(), model=model)

    @pytest.mark.parametrize("cls", TYPES)
    @pytest.mark.parametrize("model", ["all_nodes", None, 1.5, []])
    def test_bad_model_type(self, cls, model):
        with pytest.raises(TypeError):
            cls(example_index(), model=model)

    @pytest.mark.parametrize("cls", TYPES)
    def test_bad_model_not_initialised(self, cls):
        algorithm = cls.__new__(cls)
        with pytest.raises(ValueError, match="Bad parameter value"):
            algorithm.__init__(example_index(), model=BAD_MODELS[0])
        with pytest.raises(SystemError, match=f"{cls.__name__} not initialised"):
            run_object(algorithm, haplotype(NODE_HAPLOTYPES[1]))

    @pytest.mark.parametrize("cls", TYPES)
    def test_many_objects_for_an_index(self, cls):
        # Each has a reference to the Index
        index = example_index()
        algorithms = [cls(index) for _ in range(5)]
        h = haplotype(NODE_HAPLOTYPES[1])
        del index
        expected = run_object(algorithms[0], h)
        for algorithm in algorithms:
            assert_results_equal(run_object(algorithm, h), expected)

    @pytest.mark.parametrize("method", METHODS)
    def test_uninitialised(self, method):
        cls, name = ALGORITHMS[method]
        run = getattr(cls.__new__(cls), name)
        with pytest.raises(SystemError, match=f"{cls.__name__} not initialised"):
            run_method(run, method, haplotype(NODE_HAPLOTYPES[1]))

    def test_allele_probabilities_uninitialised(self):
        allele_probabilities = _tsls.AlleleProbabilities.__new__(
            _tsls.AlleleProbabilities
        )
        with pytest.raises(SystemError, match="AlleleProbabilities not initialised"):
            allele_probabilities.run(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE)

    @pytest.mark.parametrize("cls", TYPES)
    def test_failed_init(self, cls):
        # An object is not initialised if its arguments are not parsed
        algorithm = cls.__new__(cls)
        with pytest.raises(TypeError):
            algorithm.__init__(None)
        with pytest.raises(SystemError, match="not initialised"):
            run_object(algorithm, haplotype(NODE_HAPLOTYPES[1]))

    @pytest.mark.parametrize("method", PATH_METHODS)
    @pytest.mark.parametrize(
        ("seed", "error"),
        [(-1, OverflowError), (2**64, OverflowError), (1.5, TypeError)],
    )
    def test_bad_seed(self, method, seed, error):
        run = make_method(example_index(), method)
        with pytest.raises(error):
            run([0] * NUM_SITES, RATE, RATE, 0, NUM_SITES, seed=seed)

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize(
        "name", ["likelihood_threshold", "relative_prune_threshold"]
    )
    def test_no_other_thresholds(self, method, name):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(TypeError):
            run_method(run, method, h, **{name: 0.5})

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("size", [0, 1, NUM_SITES - 1, NUM_SITES + 1])
    def test_haplotype_size(self, method, size):
        run = make_method(example_index(), method)
        with pytest.raises(ValueError, match="haplotype"):
            run_method(run, method, np.zeros(size, dtype=np.int8))

    @pytest.mark.parametrize("method", METHODS)
    def test_bad_haplotype(self, method):
        run = make_method(example_index(), method)
        for bad_value in [
            np.zeros((NUM_SITES, 1), dtype=np.int8),
            ["A", "C", "G"],
            0,
            None,
        ]:
            with pytest.raises(ValueError):
                run_method(run, method, bad_value)

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("allele", [-2, -128, 2, 127])
    def test_bad_haplotype_allele(self, method, allele):
        # The first site has two alleles
        run = make_method(example_index(), method)
        with pytest.raises(ValueError, match="Haplotype allele"):
            run_method(run, method, haplotype([allele, 0, 0]))

    @pytest.mark.parametrize("method", METHODS)
    def test_haplotype_allele_out_of_range(self, method):
        run = make_method(example_index(), method)
        for bad_value in [128, -129, 2**40]:
            with pytest.raises((ValueError, OverflowError)):
                run_method(run, method, [bad_value, 0, 0])

    @pytest.mark.parametrize("method", METHODS)
    def test_missing_data(self, method):
        run = make_method(example_index(), method)
        h = haplotype([_tsls.MISSING_DATA] * NUM_SITES)
        result = run_method(run, method, h)
        if method in VITERBI_METHODS:
            # Any node matches, and the path gives its haplotype
            path_length, _, _, parent, matched = result[:5]
            assert path_length == 1
            assert list(matched) == ALL_NODE_HAPLOTYPES[parent[0]]

    @pytest.mark.parametrize("method", METHODS)
    def test_haplotype_array_like(self, method):
        run = make_method(example_index(), method)
        expected = run_method(run, method, haplotype(NODE_HAPLOTYPES[0]))
        spaced = np.zeros(2 * NUM_SITES, dtype=np.int8)
        spaced[::2] = NODE_HAPLOTYPES[0]
        read_only = haplotype(NODE_HAPLOTYPES[0])
        read_only.flags.writeable = False
        for h in [NODE_HAPLOTYPES[0], tuple(NODE_HAPLOTYPES[0]), spaced[::2], read_only]:
            result = run_method(run, method, h)
            if method in VITERBI_METHODS:
                assert list(result[3][: result[0]]) == [0]
                assert list(result[4]) == NODE_HAPLOTYPES[0]
            else:
                assert_results_equal(result, expected)

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("dtype", [np.int16, np.int64, np.uint8, np.float64])
    def test_haplotype_dtype(self, method, dtype):
        # An array must have a type that is cast to int8 without loss
        run = make_method(example_index(), method)
        with pytest.raises(TypeError, match="Cannot cast"):
            run_method(run, method, np.array(NODE_HAPLOTYPES[0], dtype=dtype))

    @pytest.mark.parametrize("method", METHODS)
    def test_arguments_not_changed(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        recombination = np.full(NUM_SITES, 0.02)
        mismatch = np.full(NUM_SITES, 0.03)
        run_method(run, method, h, recombination, mismatch)
        assert list(h) == NODE_HAPLOTYPES[0]
        assert np.all(recombination == 0.02)
        assert np.all(mismatch == 0.03)

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("name", ["recombination", "mismatch"])
    @pytest.mark.parametrize("size", [0, 1, NUM_SITES - 1, NUM_SITES + 1])
    def test_rate_size(self, method, name, size):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(ValueError, match=f"Size of {name} array"):
            run_method(run, method, h, **{name: np.full(size, 0.01)})

    @pytest.mark.parametrize("method", METHODS)
    @pytest.mark.parametrize("name", ["recombination", "mismatch"])
    def test_bad_rate(self, method, name):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        # The rates are arrays: a number is not a rate for every site
        for bad_value in [
            0.01,
            np.full((NUM_SITES, 1), 0.01),
            ["a", "b", "c"],
            None,
        ]:
            with pytest.raises(ValueError):
                run_method(run, method, h, **{name: bad_value})

    @pytest.mark.parametrize("method", METHODS)
    def test_rate_array_like(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        expected = run_method(run, method, h)
        spaced = np.zeros(2 * NUM_SITES)
        spaced[::2] = RATE
        for rate in [list(RATE), tuple(RATE), RATE.astype(np.float32), spaced[::2]]:
            result = run_method(run, method, h, rate, rate)
            if method in VITERBI_METHODS:
                assert list(result[3][: result[0]]) == [0]
            elif not isinstance(rate, np.ndarray) or rate.dtype == np.float64:
                assert_results_equal(result, expected)

    @pytest.mark.parametrize(
        "method", ["viterbi", "viterbi_matrix", "path_sampler", "forward"]
    )
    def test_match_impossible(self, method):
        # No node has G at the first site, and there is no mismatch
        run = make_method(acgt_index(), method)
        h = haplotype([ACGT.index("G"), 0, 0])
        zero = np.zeros(NUM_SITES)
        with pytest.raises(_tsls.MatchImpossible):
            run_method(run, method, h, RATE, zero)
        # The object can be used after the error
        result = run_method(run, method, haplotype(ACGT_NODE_HAPLOTYPES[1]), RATE, zero)
        if method in VITERBI_METHODS:
            assert list(result[3][: result[0]]) == [1]


class TestViterbi:
    """
    Tests for the Viterbi C Python interface.
    """

    def test_run(self):
        viterbi = _tsls.Viterbi(example_index())
        result = viterbi.run(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, 0, NUM_SITES)
        assert isinstance(result, tuple)
        assert len(result) == 8
        path_length, left, right, parent, matched, left_min, left_max = result[:7]
        assert isinstance(path_length, int)
        assert path_length == 1
        # The arrays have room for a path with an edge for each site
        assert left.dtype == np.float64
        assert left.shape == (NUM_SITES,)
        assert right.dtype == np.float64
        assert right.shape == (NUM_SITES,)
        assert parent.dtype == np.int32
        assert parent.shape == (NUM_SITES,)
        assert matched.dtype == np.int8
        assert matched.shape == (NUM_SITES,)
        assert left_min.dtype == np.float64
        assert left_min.shape == (NUM_SITES,)
        assert left_max.dtype == np.float64
        assert left_max.shape == (NUM_SITES,)
        assert left[0] == 0
        assert right[0] == 8
        assert parent[0] == 1
        assert list(matched) == NODE_HAPLOTYPES[1]
        # The start of the path is where it is
        assert left_min[0] == 0
        assert left_max[0] == 0

    def test_recombinant(self):
        # Node 0 at the first site, and node 2, 3 or 5 after it
        # with a mismatch that is much less likely than a recombination
        viterbi = _tsls.Viterbi(example_index())
        result = viterbi.run(
            haplotype([1, 0, 1]), np.full(NUM_SITES, 0.1), np.full(NUM_SITES, 1e-6), 0, 3
        )
        path_length, left, right, parent, matched, left_min, left_max = result[:7]
        assert path_length == 2
        # The path is from right to left
        assert list(left[:2]) == [3, 0]
        assert list(right[:2]) == [8, 3]
        assert parent[0] in SAME_HAPLOTYPE[5]
        assert parent[1] == 0
        assert list(matched) == [1, 0, 1]
        # The breakpoint can't move: the nodes differ at the sites either
        # side of it
        assert list(left_min[:2]) == [3, 0]
        assert list(left_max[:2]) == [3, 0]

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_statistics(self, method):
        run = make_method(example_index(), method)
        result = run(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, 0, NUM_SITES)
        assert isinstance(result[7], tuple)
        assert len(result[7]) == len(STATISTICS)
        statistics = dict(zip(STATISTICS, result[7]))
        for name in [
            "mean_traceback_size",
            "mean_num_values",
            "mean_num_updated",
            "mean_delta_size",
        ]:
            assert isinstance(statistics[name], float), name
            assert 0 < statistics[name] <= NUM_NODES, name
        for name in ["max_num_values", "num_sparse_sites"]:
            assert isinstance(statistics[name], int), name
        assert statistics["mean_num_values"] <= statistics["max_num_values"]
        assert statistics["max_num_values"] <= NUM_NODES
        assert 0 <= statistics["num_sparse_sites"] <= NUM_SITES

    def test_statistics_are_of_the_run(self):
        # The statistics are those of the run that returns them
        viterbi = _tsls.Viterbi(example_index())
        args = (haplotype(NODE_HAPLOTYPES[1]), RATE, RATE)
        whole = viterbi.run(*args, 0, NUM_SITES)[7]
        window = viterbi.run(*args, 1, 2)[7]
        assert window != whole
        assert viterbi.run(*args, 0, NUM_SITES)[7] == whole

    def test_no_statistics_attributes(self):
        viterbi = _tsls.Viterbi(example_index())
        viterbi.run(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, 0, NUM_SITES)
        for name in STATISTICS:
            assert not hasattr(viterbi, name)

    def test_sparse_min_sites(self):
        # A tree is numbered, and its sites can then be processed sparsely,
        # if it has at least sparse_min_sites sites. The default is 16,
        # whatever the run before used.
        viterbi = _tsls.Viterbi(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        for sparse_min_sites, sparse in [
            (1, True),
            (None, False),
            (NUM_SITES, True),
            (NUM_SITES + 1, False),
            (1, True),
            (2**31 - 1, False),
        ]:
            kwargs = {}
            if sparse_min_sites is not None:
                kwargs["sparse_min_sites"] = sparse_min_sites
            result = viterbi.run(h, RATE, RATE, 0, NUM_SITES, **kwargs)
            assert list(result[3][: result[0]]) == [0]
            num_sparse_sites = result[7][STATISTICS.index("num_sparse_sites")]
            assert (num_sparse_sites > 0) == sparse

    def test_total_memory(self):
        viterbi = _tsls.Viterbi(example_index())
        assert isinstance(viterbi.total_memory, int)
        viterbi.run(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, 0, NUM_SITES)
        assert viterbi.total_memory > 0

    def test_total_memory_read_only(self):
        viterbi = _tsls.Viterbi(example_index())
        with pytest.raises(AttributeError):
            viterbi.total_memory = 0
        with pytest.raises(AttributeError):
            del viterbi.total_memory

    def test_release_memory(self):
        viterbi = _tsls.Viterbi(example_index())
        args = (haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, 0, NUM_SITES)
        baseline = viterbi.total_memory
        expected = viterbi.run(*args)
        assert viterbi.total_memory >= baseline
        # The traceback is as it was before the first run
        assert viterbi._release_memory() is None
        assert viterbi.total_memory == baseline
        assert_results_equal(viterbi.run(*args), expected)
        with pytest.raises(TypeError):
            viterbi._release_memory(0)

    def test_uninitialised(self):
        viterbi = _tsls.Viterbi.__new__(_tsls.Viterbi)
        with pytest.raises(SystemError, match="Viterbi not initialised"):
            _ = viterbi.total_memory
        with pytest.raises(SystemError, match="Viterbi not initialised"):
            viterbi._release_memory()

    def test_match_impossible_recombination(self):
        # No node is in both trees, and there is no recombination
        ts = disjoint_trees_ts()
        index = _tsls.Index(tables_dict(ts))
        viterbi = _tsls.Viterbi(index)
        h = haplotype([1, 1])
        rate = np.full(ts.num_sites, 0.01)
        zero = np.zeros(ts.num_sites)
        with pytest.raises(
            _tsls.MatchImpossible, match="recombination probability is zero"
        ):
            viterbi.run(h, zero, rate, 0, ts.num_sites)
        with pytest.raises(_tsls.MatchImpossible, match="Unexpected failure"):
            _tsls.Forward(index).run(h, zero, rate)
        # Nodes 0 and 3 with recombination
        path_length, left, right, parent = viterbi.run(h, rate, rate, 0, 2)[:4]
        assert path_length == 2
        assert list(parent[:2]) == [3, 0]
        # The path changes node at the position of the second site
        assert list(left[:2]) == [7, 0]
        assert list(right[:2]) == [10, 7]

    def test_matrix(self):
        viterbi = _tsls.Viterbi(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        result = viterbi.run_matrix(h, RATE, RATE, 0, NUM_SITES)
        assert isinstance(result, tuple)
        assert len(result) == 9
        expected = viterbi.run(h, RATE, RATE, 0, NUM_SITES)
        assert result[0] == expected[0]
        for a, b in zip(result[1:7], expected[1:7]):
            np.testing.assert_array_equal(a[: result[0]], b[: result[0]])
        assert_compressed_matrix(result[8], with_flags=True)
        norm, offsets, nodes, values, flags = result[8]
        assert np.all(norm > 0)
        # The values are normalised so that the largest at a site is 1,
        # which is the value of node 1 at the last site
        for j in range(NUM_SITES):
            assert np.max(values[offsets[j] : offsets[j + 1]]) == 1
        last = slice(offsets[-2], offsets[-1])
        assert nodes[last][np.argmax(values[last])] == 1

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_window(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[1])
        result = run(h, RATE, RATE, 1, 2)
        path_length, left, right, parent, matched = result[:5]
        assert path_length == 1
        assert parent[0] == 1
        # The sites that are not matched are missing data
        assert list(matched) == [_tsls.MISSING_DATA, 2, _tsls.MISSING_DATA]
        if method == "viterbi_matrix":
            norm, offsets, nodes, values, flags = result[8]
            assert offsets.shape == (NUM_SITES + 1,)
            # There are only values for the site in the window
            assert list(np.diff(offsets.astype(np.int64)) > 0) == [False, True, False]

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_keywords(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        kwargs = dict(
            haplotype=h,
            recombination=RATE,
            mismatch=RATE,
            start=0,
            end=NUM_SITES,
            prune_threshold=0.5,
        )
        if method == "viterbi":
            kwargs["sparse_min_sites"] = 1
        result = run(**kwargs)
        assert list(result[3][: result[0]]) == [0]
        assert list(result[4]) == NODE_HAPLOTYPES[0]

    def test_matrix_no_sparse_min_sites(self):
        # Storing the values processes every site in full
        viterbi = _tsls.Viterbi(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(TypeError, match="sparse_min_sites"):
            viterbi.run_matrix(h, RATE, RATE, 0, NUM_SITES, sparse_min_sites=1)
        with pytest.raises(TypeError):
            viterbi.run_matrix(h, RATE, RATE, 0, NUM_SITES, 0.5, 1)
        result = viterbi.run(h, RATE, RATE, 0, NUM_SITES, 0.5, 1)
        assert list(result[3][: result[0]]) == [0]

    @pytest.mark.parametrize("sparse_min_sites", [0, -1, -(2**31)])
    def test_bad_sparse_min_sites(self, sparse_min_sites):
        viterbi = _tsls.Viterbi(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(ValueError, match="Bad parameter value"):
            viterbi.run(h, RATE, RATE, 0, NUM_SITES, sparse_min_sites=sparse_min_sites)
        # The Viterbi can still be used
        result = viterbi.run(h, RATE, RATE, 0, NUM_SITES)
        assert list(result[3][: result[0]]) == [0]

    def test_bad_sparse_min_sites_type(self):
        viterbi = _tsls.Viterbi(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        for bad_value in ["x", None, 1.5, []]:
            with pytest.raises(TypeError):
                viterbi.run(h, RATE, RATE, 0, NUM_SITES, sparse_min_sites=bad_value)
        with pytest.raises(OverflowError):
            viterbi.run(h, RATE, RATE, 0, NUM_SITES, sparse_min_sites=2**31)

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_missing_arguments(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        args = [h, RATE, RATE, 0, NUM_SITES]
        for k in range(len(args)):
            with pytest.raises(TypeError):
                run(*args[:k])

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_too_many_arguments(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(TypeError):
            run(h, RATE, RATE, 0, NUM_SITES, 0, 0, 0, 0)
        # The seed is a keyword
        with pytest.raises(TypeError):
            run(h, RATE, RATE, 0, NUM_SITES, 0, 1, 1)
        with pytest.raises(TypeError):
            run(h, RATE, RATE, 0, NUM_SITES, matrix=True)

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    @pytest.mark.parametrize(
        ("start", "end"),
        [(-1, 3), (0, 4), (0, 0), (2, 2), (2, 1), (3, 3), (3, 4), (-2, -1)],
    )
    def test_bad_site_range(self, method, start, end):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(ValueError, match="site range"):
            run(h, RATE, RATE, start, end)

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_bad_site_range_type(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        for bad_value in [None, "0", 0.5, [0]]:
            with pytest.raises(TypeError):
                run(h, RATE, RATE, bad_value, NUM_SITES)
            with pytest.raises(TypeError):
                run(h, RATE, RATE, 0, bad_value)
        with pytest.raises(OverflowError):
            run(h, RATE, RATE, 0, 2**31)

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    @pytest.mark.parametrize("side", ["left_parent", "right_parent"])
    def test_boundary_parent(self, method, side):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        for node in [-1, NUM_NODES, 2**32]:
            with pytest.raises(ValueError, match="boundary parent"):
                run(h, RATE, RATE, 1, 2, **{side: node})
        with pytest.raises(TypeError):
            run(h, RATE, RATE, 1, 2, **{side: 0.5})
        with pytest.raises(ValueError, match="neighbouring site"):
            run(h, RATE, RATE, 0, NUM_SITES, **{side: 0})
        result = run(h, RATE, RATE, 1, 2, **{side: 0})
        assert list(result[3][: result[0]]) == [0]

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_right_boundary_rate(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        for rate in [-0.1, 1.1, np.nan]:
            with pytest.raises(ValueError, match="Bad parameter value"):
                run(h, [0, 0, rate], RATE, 1, 2, right_parent=0)
        run(h, RATE, [0, 0, np.nan], 1, 2, right_parent=0)

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_bad_prune_threshold(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        for bad_value in [-0.1, 1.1, np.nan, np.inf, -np.inf]:
            with pytest.raises(ValueError, match="pruning"):
                run(h, RATE, RATE, 0, NUM_SITES, prune_threshold=bad_value)
        for bad_value in [None, "0.5", [0.5]]:
            with pytest.raises(TypeError):
                run(h, RATE, RATE, 0, NUM_SITES, prune_threshold=bad_value)

    @pytest.mark.parametrize("method", VITERBI_METHODS)
    def test_prune_threshold_limits(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[0])
        for value in [0, 1]:
            result = run(h, RATE, RATE, 0, NUM_SITES, prune_threshold=value)
            assert list(result[3][: result[0]]) == [0]

    def test_match_impossible_mismatch(self):
        viterbi = _tsls.Viterbi(acgt_index())
        h = haplotype([ACGT.index("G"), 0, 0])
        with pytest.raises(
            _tsls.MatchImpossible, match="mismatch probability is 0 or 1"
        ):
            viterbi.run(h, RATE, np.zeros(NUM_SITES), 0, NUM_SITES)

    def test_match_impossible_is_not_a_library_error(self):
        viterbi = _tsls.Viterbi(acgt_index())
        h = haplotype([ACGT.index("G"), 0, 0])
        with pytest.raises(_tsls.MatchImpossible) as excinfo:
            viterbi.run(h, RATE, np.zeros(NUM_SITES), 0, NUM_SITES)
        assert excinfo.type is _tsls.MatchImpossible
        assert not isinstance(excinfo.value, (ValueError, _tsls.LibraryError))


class TestPathSampler:
    """
    Tests for the PathSampler C Python interface.
    """

    def test_run(self):
        path_sampler = _tsls.PathSampler(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        result = path_sampler.run(h, RATE, RATE, 0, NUM_SITES, seed=1)
        assert isinstance(result, tuple)
        assert len(result) == 6
        path_length, left, right, parent, matched, log_likelihood = result
        assert isinstance(path_length, int)
        assert 0 < path_length <= NUM_SITES
        # The arrays have room for a path with an edge for each site
        assert left.dtype == np.float64
        assert left.shape == (NUM_SITES,)
        assert right.dtype == np.float64
        assert right.shape == (NUM_SITES,)
        assert parent.dtype == np.int32
        assert parent.shape == (NUM_SITES,)
        assert matched.dtype == np.int8
        assert matched.shape == (NUM_SITES,)
        # The path is from right to left
        assert right[0] == 8
        assert left[path_length - 1] == 0
        assert isinstance(log_likelihood, float)
        norm = _tsls.Forward(example_index()).run(h, RATE, RATE)[0]
        np.testing.assert_allclose(log_likelihood, np.sum(np.log(norm)))

    def test_seed(self):
        # The path is a function of the seed
        path_sampler = _tsls.PathSampler(example_index())
        args = (haplotype(NODE_HAPLOTYPES[0]), np.full(NUM_SITES, 0.5), RATE)
        results = [
            path_sampler.run(*args, 0, NUM_SITES, seed=seed)
            for seed in [*range(20), np.uint64(2**64 - 1)]
        ]
        again = path_sampler.run(*args, 0, NUM_SITES, seed=0)
        assert_results_equal(again, results[0])
        parents = {tuple(result[3][: result[0]]) for result in results}
        assert len(parents) > 1

    def test_window(self):
        path_sampler = _tsls.PathSampler(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        path_length, left, right, parent, matched, _ = path_sampler.run(
            h, RATE, RATE, 1, 2, seed=1
        )
        assert path_length == 1
        # The sites that are not matched are missing data
        assert matched[0] == _tsls.MISSING_DATA
        assert matched[2] == _tsls.MISSING_DATA
        assert matched[1] == ALL_NODE_HAPLOTYPES[parent[0]][1]

    def test_keywords(self):
        path_sampler = _tsls.PathSampler(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        expected = path_sampler.run(h, RATE, RATE, 0, NUM_SITES, seed=3)
        result = path_sampler.run(
            haplotype=h,
            recombination=RATE,
            mismatch=RATE,
            start=0,
            end=NUM_SITES,
            seed=3,
        )
        assert_results_equal(result, expected)

    def test_no_seed(self):
        path_sampler = _tsls.PathSampler(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        for seed in [{}, {"seed": None}]:
            with pytest.raises(TypeError, match="seed"):
                path_sampler.run(h, RATE, RATE, 0, NUM_SITES, **seed)
        # The seed is a keyword
        with pytest.raises(TypeError):
            path_sampler.run(h, RATE, RATE, 0, NUM_SITES, 1)

    def test_arguments(self):
        path_sampler = _tsls.PathSampler(example_index())
        args = [haplotype(NODE_HAPLOTYPES[0]), RATE, RATE, 0, NUM_SITES]
        for k in range(len(args)):
            with pytest.raises(TypeError):
                path_sampler.run(*args[:k], seed=1)
        # There is no pruning, and every site is processed in full
        for name in ["prune_threshold", "sparse_min_sites"]:
            with pytest.raises(TypeError):
                path_sampler.run(*args, seed=1, **{name: 1})

    @pytest.mark.parametrize(("start", "end"), [(0, 0), (-1, 2), (0, NUM_SITES + 1)])
    def test_bad_site_range(self, start, end):
        path_sampler = _tsls.PathSampler(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(ValueError, match="site range"):
            path_sampler.run(h, RATE, RATE, start, end, seed=0)

    @pytest.mark.parametrize("name", ["recombination", "mismatch"])
    def test_bad_rate_value(self, name):
        path_sampler = _tsls.PathSampler(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        for bad_value in [-0.1, 1.1, np.nan, np.inf]:
            rates = {"recombination": RATE, "mismatch": RATE}
            rates[name] = np.full(NUM_SITES, bad_value)
            with pytest.raises(ValueError):
                path_sampler.run(h, start=0, end=NUM_SITES, seed=0, **rates)
        # The PathSampler can be used after the error
        result = path_sampler.run(h, RATE, RATE, 0, NUM_SITES, seed=0)
        assert result[0] > 0


class TestForwardBackward:
    """
    Tests for the Forward and Backward C Python interfaces.
    """

    def test_backward_normalisation_factor(self):
        # The normalisation factors returned are those given
        index = example_index()
        h = haplotype(NODE_HAPLOTYPES[1])
        forward_norm = _tsls.Forward(index).run(h, RATE, RATE)[0]
        backward = _tsls.Backward(index)
        norm = backward.run(h, RATE, RATE, forward_norm)[0]
        np.testing.assert_array_equal(norm, forward_norm)
        assert norm is not forward_norm
        norm = backward.run(h, RATE, RATE, list(2 * forward_norm))[0]
        np.testing.assert_array_equal(norm, 2 * forward_norm)

    @pytest.mark.parametrize("method", MATRIX_METHODS)
    def test_matrix(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[1])
        result = run_method(run, method, h)
        assert_compressed_matrix(result, with_flags=False)
        norm, offsets, nodes, values = result
        assert np.all(norm > 0)
        for j in range(NUM_SITES):
            site_nodes = nodes[offsets[j] : offsets[j + 1]]
            assert len(set(site_nodes)) == len(site_nodes)

    def test_forward_values(self):
        # The values of the nodes with their own value at the last site are
        # normalised, and node 1 is the most likely
        forward = _tsls.Forward(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        norm, offsets, nodes, values = forward.run(h, RATE, RATE)
        last = slice(offsets[-2], offsets[-1])
        assert nodes[last][np.argmax(values[last])] == 1
        assert np.all(values <= 1)

    def test_forward_keywords(self):
        forward = _tsls.Forward(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        result = forward.run(
            haplotype=h,
            recombination=RATE,
            mismatch=RATE,
        )
        assert_compressed_matrix(result, with_flags=False)

    def test_backward_keywords(self):
        backward = _tsls.Backward(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        result = backward.run(
            haplotype=h,
            recombination=RATE,
            mismatch=RATE,
            normalisation_factor=np.ones(NUM_SITES),
        )
        assert_compressed_matrix(result, with_flags=False)

    def test_forward_missing_arguments(self):
        forward = _tsls.Forward(example_index())
        args = [haplotype(NODE_HAPLOTYPES[1]), RATE, RATE]
        for k in range(len(args)):
            with pytest.raises(TypeError):
                forward.run(*args[:k])

    def test_backward_missing_arguments(self):
        backward = _tsls.Backward(example_index())
        args = [haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, np.ones(NUM_SITES)]
        for k in range(len(args)):
            with pytest.raises(TypeError):
                backward.run(*args[:k])

    @pytest.mark.parametrize("method", MATRIX_METHODS)
    def test_matrix_unknown_arguments(self, method):
        # The matrices are for all the sites, and the options of Viterbi
        # are not arguments
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[1])
        with pytest.raises(TypeError):
            run_method(run, method, h, start=0)
        with pytest.raises(TypeError):
            run_method(run, method, h, end=NUM_SITES)
        with pytest.raises(TypeError):
            run_method(run, method, h, prune_threshold=0.5)
        with pytest.raises(TypeError):
            run_method(run, method, h, sparse_min_sites=1)

    @pytest.mark.parametrize("method", MATRIX_METHODS)
    def test_matrix_too_many_arguments(self, method):
        run = make_method(example_index(), method)
        h = haplotype(NODE_HAPLOTYPES[1])
        args = [h, RATE, RATE]
        if method == "backward":
            args.append(np.ones(NUM_SITES))
        with pytest.raises(TypeError):
            run(*args, 0.5)

    @pytest.mark.parametrize("size", [0, 1, NUM_SITES - 1, NUM_SITES + 1])
    def test_backward_normalisation_factor_size(self, size):
        backward = _tsls.Backward(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        with pytest.raises(ValueError, match="normalisation_factor must have length"):
            backward.run(h, RATE, RATE, np.ones(size))

    def test_backward_bad_normalisation_factor(self):
        backward = _tsls.Backward(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        for bad_value in [1.0, np.ones((NUM_SITES, 1)), ["a", "b", "c"], None]:
            with pytest.raises(ValueError):
                backward.run(h, RATE, RATE, bad_value)

    @pytest.mark.parametrize("value", [0, -1, np.nan, -np.inf])
    def test_backward_normalisation_factor_not_positive(self, value):
        backward = _tsls.Backward(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        for site in range(NUM_SITES):
            norm = np.ones(NUM_SITES)
            norm[site] = value
            with pytest.raises(ValueError, match="normalisation factors must be > 0"):
                backward.run(h, RATE, RATE, norm)


class TestAlleleProbabilities:
    """
    Tests for the AlleleProbabilities C Python interface.
    """

    def test_run(self):
        index = example_index()
        allele_probabilities = _tsls.AlleleProbabilities(index)
        h = haplotype(NODE_HAPLOTYPES[1])
        result = allele_probabilities.run(h, RATE, RATE)
        assert isinstance(result, tuple)
        assert len(result) == 2
        probabilities, norm = result
        # A column for each allele of the site with the most alleles
        assert probabilities.dtype == np.float64
        assert probabilities.shape == (NUM_SITES, 3)
        assert np.all(probabilities[[0, 2], 2] == 0)
        np.testing.assert_allclose(np.sum(probabilities, axis=1), 1)
        # Node 1 is the most likely, so its alleles are
        assert list(np.argmax(probabilities, axis=1)) == NODE_HAPLOTYPES[1]
        assert norm.dtype == np.float64
        assert norm.shape == (NUM_SITES,)
        # The normalisation factors of the forward algorithm
        forward_norm = _tsls.Forward(index).run(h, RATE, RATE)[0]
        np.testing.assert_allclose(norm, forward_norm)

    def test_no_data(self):
        # Every node is in the tree, so with no alleles they are equally
        # likely, and the probability of an allele is the fraction of the
        # nodes that have it
        allele_probabilities = _tsls.AlleleProbabilities(example_index())
        h = haplotype([_tsls.MISSING_DATA] * NUM_SITES)
        probabilities, norm = allele_probabilities.run(h, RATE, RATE)
        states = np.array(ALL_NODE_HAPLOTYPES)
        for allele in range(3):
            np.testing.assert_allclose(
                probabilities[:, allele], np.mean(states == allele, axis=0), atol=1e-12
            )
        # The sites have 2, 3 and 2 alleles
        np.testing.assert_allclose(norm, 1 - np.array([1, 2, 1]) * RATE)

    def test_all_alleles(self):
        allele_probabilities = _tsls.AlleleProbabilities(acgt_index())
        h = haplotype(ACGT_NODE_HAPLOTYPES[0])
        probabilities, _ = allele_probabilities.run(h, RATE, RATE)
        assert probabilities.shape == (NUM_SITES, len(ACGT))
        assert list(np.argmax(probabilities, axis=1)) == ACGT_NODE_HAPLOTYPES[0]

    def test_keywords(self):
        allele_probabilities = _tsls.AlleleProbabilities(example_index())
        h = haplotype(NODE_HAPLOTYPES[1])
        expected = allele_probabilities.run(h, RATE, RATE)
        result = allele_probabilities.run(haplotype=h, recombination=RATE, mismatch=RATE)
        for a, b in zip(result, expected):
            np.testing.assert_array_equal(a, b)

    def test_arguments(self):
        allele_probabilities = _tsls.AlleleProbabilities(example_index())
        args = [haplotype(NODE_HAPLOTYPES[1]), RATE, RATE]
        for k in range(len(args)):
            with pytest.raises(TypeError):
                allele_probabilities.run(*args[:k])
        with pytest.raises(TypeError):
            allele_probabilities.run(*args, np.ones(NUM_SITES))
        # The sites are not a window, and there is no pruning
        for name in ["start", "end", "prune_threshold", "normalisation_factor"]:
            with pytest.raises(TypeError):
                allele_probabilities.run(*args, **{name: 0})

    def test_repeated_runs(self):
        # A run leaves nothing for the runs after it but its memory
        index = example_index()
        allele_probabilities = _tsls.AlleleProbabilities(index)
        for _ in range(2):
            for h in NODE_HAPLOTYPES.values():
                result = allele_probabilities.run(haplotype(h), RATE, RATE)
                expected = _tsls.AlleleProbabilities(index).run(haplotype(h), RATE, RATE)
                for a, b in zip(result, expected):
                    np.testing.assert_array_equal(a, b)

    @pytest.mark.parametrize("size", [0, 1, NUM_SITES - 1, NUM_SITES + 1])
    def test_haplotype_size(self, size):
        allele_probabilities = _tsls.AlleleProbabilities(example_index())
        with pytest.raises(ValueError, match="haplotype"):
            allele_probabilities.run(np.zeros(size, dtype=np.int8), RATE, RATE)

    def test_bad_haplotype(self):
        allele_probabilities = _tsls.AlleleProbabilities(example_index())
        for bad_value in [
            np.zeros((NUM_SITES, 1), dtype=np.int8),
            ["A", "C", "G"],
            0,
            None,
        ]:
            with pytest.raises(ValueError):
                allele_probabilities.run(bad_value, RATE, RATE)
        with pytest.raises(TypeError, match="Cannot cast"):
            allele_probabilities.run(np.zeros(NUM_SITES, dtype=np.int64), RATE, RATE)

    @pytest.mark.parametrize("allele", [-2, -128, 2, 127])
    def test_bad_haplotype_allele(self, allele):
        # The first site has two alleles
        allele_probabilities = _tsls.AlleleProbabilities(example_index())
        with pytest.raises(ValueError, match="Haplotype allele"):
            allele_probabilities.run(haplotype([allele, 0, 0]), RATE, RATE)
        # The AlleleProbabilities can be used after the error
        allele_probabilities.run(haplotype([0, 0, 0]), RATE, RATE)

    @pytest.mark.parametrize("name", ["recombination", "mismatch"])
    @pytest.mark.parametrize("size", [0, 1, NUM_SITES - 1, NUM_SITES + 1])
    def test_rate_size(self, name, size):
        allele_probabilities = _tsls.AlleleProbabilities(example_index())
        rates = {"recombination": RATE, "mismatch": RATE}
        rates[name] = np.full(size, 0.01)
        with pytest.raises(ValueError, match=f"Size of {name} array"):
            allele_probabilities.run(haplotype(NODE_HAPLOTYPES[0]), **rates)

    @pytest.mark.parametrize("name", ["recombination", "mismatch"])
    def test_bad_rate(self, name):
        allele_probabilities = _tsls.AlleleProbabilities(example_index())
        # The rates are arrays: a number is not a rate for every site
        for bad_value in [0.01, np.full((NUM_SITES, 1), 0.01), ["a", "b", "c"], None]:
            rates = {"recombination": RATE, "mismatch": RATE}
            rates[name] = bad_value
            with pytest.raises(ValueError):
                allele_probabilities.run(haplotype(NODE_HAPLOTYPES[0]), **rates)

    def test_array_like(self):
        allele_probabilities = _tsls.AlleleProbabilities(example_index())
        expected = allele_probabilities.run(haplotype(NODE_HAPLOTYPES[0]), RATE, RATE)
        spaced = np.zeros(2 * NUM_SITES, dtype=np.int8)
        spaced[::2] = NODE_HAPLOTYPES[0]
        read_only = haplotype(NODE_HAPLOTYPES[0])
        read_only.flags.writeable = False
        spaced_rate = np.zeros(2 * NUM_SITES)
        spaced_rate[::2] = RATE
        haplotypes = [NODE_HAPLOTYPES[0], tuple(NODE_HAPLOTYPES[0]), spaced[::2]]
        haplotypes.append(read_only)
        for h in haplotypes:
            for rate in [RATE, list(RATE), tuple(RATE), spaced_rate[::2]]:
                result = allele_probabilities.run(h, rate, rate)
                for a, b in zip(result, expected):
                    np.testing.assert_array_equal(a, b)

    def test_arguments_not_changed(self):
        allele_probabilities = _tsls.AlleleProbabilities(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        recombination = np.full(NUM_SITES, 0.02)
        mismatch = np.full(NUM_SITES, 0.03)
        allele_probabilities.run(h, recombination, mismatch)
        assert list(h) == NODE_HAPLOTYPES[0]
        assert np.all(recombination == 0.02)
        assert np.all(mismatch == 0.03)

    def test_match_impossible(self):
        # No node has G at the first site, and there is no mismatch
        allele_probabilities = _tsls.AlleleProbabilities(acgt_index())
        h = haplotype([ACGT.index("G"), 0, 0])
        zero = np.zeros(NUM_SITES)
        with pytest.raises(_tsls.MatchImpossible) as excinfo:
            allele_probabilities.run(h, RATE, zero)
        assert not isinstance(excinfo.value, (ValueError, _tsls.LibraryError))
        # The AlleleProbabilities can be used after the error
        h = haplotype(ACGT_NODE_HAPLOTYPES[1])
        probabilities, _ = allele_probabilities.run(h, RATE, zero)
        assert list(np.argmax(probabilities, axis=1)) == ACGT_NODE_HAPLOTYPES[1]


class TestModule:
    """
    Tests for the contents of the module.
    """

    def test_contents(self):
        names = {name for name in dir(_tsls) if not name.startswith("__")}
        assert names == {
            "Backward",
            "Diploid",
            "Forward",
            "Index",
            "LibraryError",
            "MISSING_DATA",
            "MODEL_ALL_NODES",
            "MODEL_CONSERVING",
            "MODEL_TREE_NODES",
            "MatchImpossible",
            "PathSampler",
            "LogLikelihood",
            "AlleleProbabilities",
            "Viterbi",
        }

    def test_missing_data(self):
        assert isinstance(_tsls.MISSING_DATA, int)
        assert _tsls.MISSING_DATA == -1

    def test_models(self):
        assert isinstance(_tsls.MODEL_ALL_NODES, int)
        assert _tsls.MODEL_ALL_NODES == 0
        assert _tsls.MODEL_TREE_NODES == 1
        assert _tsls.MODEL_CONSERVING == 2

    @pytest.mark.parametrize("name", ["LibraryError", "MatchImpossible"])
    def test_exceptions(self, name):
        error = getattr(_tsls, name)
        assert issubclass(error, Exception)
        assert error.__bases__ == (Exception,)
        assert error.__module__ == "tsls"
        assert error.__name__ == name
        with pytest.raises(error, match="message"):
            raise error("message")

    def test_exceptions_are_distinct(self):
        assert not issubclass(_tsls.MatchImpossible, _tsls.LibraryError)
        assert not issubclass(_tsls.LibraryError, _tsls.MatchImpossible)

    @pytest.mark.parametrize(
        "name",
        [
            "Index",
            "Viterbi",
            "PathSampler",
            "LogLikelihood",
            "Forward",
            "Backward",
            "Diploid",
            "AlleleProbabilities",
        ],
    )
    def test_types(self, name):
        cls = getattr(_tsls, name)
        assert isinstance(cls, type)
        assert cls.__module__ == "_tsls"
        assert cls.__name__ == name

    def test_index_subclass(self):
        # tsls.Index is a subclass, with its own attributes
        class Index(_tsls.Index):
            def __init__(self, ts):
                self.ts = ts
                super().__init__(tables_dict(ts))

        ts = example_ts()
        index = Index(ts)
        assert index.ts is ts
        assert len(index.num_alleles) == NUM_SITES
        viterbi = _tsls.Viterbi(index)
        result = viterbi.run(haplotype(NODE_HAPLOTYPES[1]), RATE, RATE, 0, NUM_SITES)
        assert list(result[3][: result[0]]) == [1]

    @pytest.mark.parametrize("cls", TYPES)
    def test_subclasses(self, cls):
        # The classes of tsls are subclasses, with their own attributes
        class Subclass(cls):
            def __init__(self, index):
                self.index = index
                super().__init__(index)

        index = example_index()
        algorithm = Subclass(index)
        assert algorithm.index is index
        h = haplotype(NODE_HAPLOTYPES[1])
        assert_results_equal(run_object(algorithm, h), run_object(cls(index), h))


class TestDiploid:
    def test_run(self):
        algorithm = _tsls.Diploid(_tsls.Index(tables_dict(disjoint_trees_ts())))
        rates = np.ones(2)
        gp, links, norm = algorithm.run(
            genotypes=[-1, 1], recombination=rates, mismatch=rates * 0, rank=2
        )
        np.testing.assert_allclose(gp, [[4 / 9, 4 / 9, 1 / 9], [0, 1, 0]])
        np.testing.assert_array_equal(links, [0, 0])
        # At site zero each homolog must both start and redraw in the tree.
        np.testing.assert_allclose(norm, [0.5**4, 1 / 9])
        for a in [gp, links, norm]:
            assert a.dtype == np.float64

    def test_errors(self):
        with pytest.raises(ValueError):
            _tsls.Diploid(acgt_index())
        with pytest.raises(SystemError):
            _tsls.Diploid.__new__(_tsls.Diploid).run()
        d = _tsls.Diploid(_tsls.Index(tables_dict(disjoint_trees_ts())))
        with pytest.raises(TypeError):
            d.run()
        with pytest.raises(ValueError, match="genotypes"):
            d.run([1], RATE, RATE)
        with pytest.raises(ValueError):
            d.run([0, 1], RATE, RATE)
        with pytest.raises(ValueError):
            d.run([0, 1], RATE[:2], RATE)
        for rank in [-1, 0, 3, 6]:
            with pytest.raises(ValueError):
                d.run([1, 1], RATE[:2], RATE[:2], rank=rank)
        with pytest.raises(ValueError):
            d.run([1, 3], RATE[:2], RATE[:2])
        with pytest.raises(_tsls.MatchImpossible):
            d.run([0, 1], [0, 0], [0, 0])


class TestLogLikelihood:
    def test_workspace(self):
        score = _tsls.LogLikelihood(example_index())
        h = haplotype(NODE_HAPLOTYPES[0])
        with pytest.raises(SystemError):
            _tsls.LogLikelihood.__new__(_tsls.LogLikelihood).run()
        with pytest.raises(TypeError):
            _tsls.LogLikelihood()
        with pytest.raises(ValueError):
            score.run(h, RATE, RATE, 0, 0)
        with pytest.raises(ValueError):
            score.run(h[:-1], RATE, RATE, 0, NUM_SITES)
        assert np.isfinite(score.run(h, RATE, RATE, 0, NUM_SITES))
