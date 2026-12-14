"""Check Viterbi medoids against explicit pairwise distances."""

import msprime
import numpy as np
import pytest
import tskit

import reference
import tsls


def medoid(tree, candidates):
    # The symmetric difference of two paths to the virtual root
    # consists of exactly the edges between their endpoints.
    paths = {}
    for u in candidates:
        path = set()
        v = u
        while v != tskit.NULL:
            path.add(v)
            v = tree.parent(v)
        paths[u] = path

    def key(u):
        return sum(len(paths[u] ^ p) for p in paths.values()), u

    return min(candidates, key=key)


class TestMedoid:
    @pytest.mark.parametrize("model", reference.MODELS)
    @pytest.mark.parametrize("seed", [12, 73, 123])
    def test_pairwise(self, model, seed):
        # Complete recombination makes the optimal set at each site
        # independent of its neighbours. All nodes matching h tie.
        ts = msprime.sim_ancestry(
            7, sequence_length=60, recombination_rate=0.15, random_seed=seed
        )
        ts = msprime.sim_mutations(ts, rate=0.4, model="binary", random_seed=seed)
        h = ts.genotype_matrix()[:, 0].astype(np.int8)
        h[::3] = -1
        a, present, _ = reference.node_states(ts, ["0", "1"])
        v = tsls.Viterbi(tsls.Index(ts, alleles=["0", "1"]), model=model)
        expected = []
        for j, site in enumerate(ts.sites()):
            tied = present[j] & ((h[j] == -1) | (a[j] == h[j]))
            expected.append(medoid(ts.at(site.position), np.flatnonzero(tied)))
        for start, end in [(0, len(h)), (2, len(h) - 1), (2, 3)]:
            args = (h, 1, 0.125, start, end)
            for path in [
                v.run(*args, tie_break="medoid", sparse_min_sites=1),
                v.run(*args, tie_break="medoid", sparse_min_sites=1000),
                v.run_matrix(*args, tie_break="medoid").path,
            ]:
                left = path.left[::-1]
                idx = (
                    np.searchsorted(left, ts.sites_position[start:end], side="right") - 1
                )
                np.testing.assert_array_equal(
                    path.parent[::-1][idx], expected[start:end]
                )

    @pytest.mark.parametrize("model", reference.MODELS)
    def test_forest(self, model):
        tables = tskit.TableCollection(2)
        for t in (0, 0, 0, 0, 1, 1, 2):
            tables.nodes.add_row(flags=1, time=t)
        for p, c in [(4, 0), (4, 1), (4, 2), (5, 3), (6, 4)]:
            tables.edges.add_row(0, 2, p, c)
        tables.sites.add_row(0, "0")
        tables.sites.add_row(1, "0")
        ts = tables.tree_sequence()
        expected = medoid(ts.first(), range(7))
        assert expected == 4
        args = (ts, [-1, -1], 1, 0.01)
        path = tsls.viterbi(*args, model=model, tie_break="medoid")
        np.testing.assert_array_equal(path.parent, [expected])
        matrix = tsls.viterbi_matrix(*args, model=model, tie_break="medoid")
        np.testing.assert_array_equal(matrix.path.parent, path.parent)

    def test_forced_source(self):
        tables = tskit.TableCollection(2)
        for t in (0, 0, 0, 0, 1, 2):
            tables.nodes.add_row(flags=1, time=t)
        # 4 and its two children disappear together. The right
        # observation forces node 3. Only forced switches have weight.
        for p, c, end in [(4, 0, 1), (4, 1, 1), (5, 2, 2), (5, 3, 2), (5, 4, 1)]:
            tables.edges.add_row(0, end, p, c)
        tables.sites.add_row(0, "0")
        tables.sites.add_row(1, "0")
        tables.mutations.add_row(0, 4, "1")
        tables.mutations.add_row(1, 3, "1")
        tables.sort()
        ts = tables.tree_sequence()
        path = tsls.viterbi(ts, [1, 1], 0, 0, model="conserving", tie_break="medoid")
        np.testing.assert_array_equal(path.parent, [3, 4])

    def test_reuse(self):
        tables = tskit.TableCollection(2)
        for t in [0, 0, 1]:
            tables.nodes.add_row(flags=1, time=t)
        tables.edges.add_row(0, 2, 2, 0)
        tables.edges.add_row(0, 2, 2, 1)
        for j in range(2):
            tables.sites.add_row(j, "0")
            tables.mutations.add_row(j, j, "1")
        v = tsls.Viterbi(tsls.Index(tables.tree_sequence(), alleles=["0", "1", "2"]))
        args = ([1, 1], 0.75, [0.25, 0])
        for method in (v.run, v.run_matrix):
            with pytest.raises(ValueError, match="tie_break"):
                method(*args, tie_break="unknown")
            with pytest.raises(ValueError, match="seed"):
                method(*args, seed=0, tie_break="medoid")
        default = v.run(*args)
        seeded = v.run(*args, seed=3)
        # Staying at 1 ties with switching from 0. Smallest ID wins.
        path = v.run(*args, tie_break="medoid")
        np.testing.assert_array_equal(path.parent, [1, 0])
        np.testing.assert_array_equal(v.run(*args).parent, default.parent)
        np.testing.assert_array_equal(v.run(*args, seed=3).parent, seeded.parent)
