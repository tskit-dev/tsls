"""
Tests for tsls.ViterbiManager, which runs matches in worker threads with
a Viterbi for each match that is running.
"""

import sys
import threading

import msprime
import numpy as np
import pytest
from test_matching import (
    ALLELES,
    EXAMPLES,
    assert_matches_equal,
    queries,
    rate_parameters,
    single_tree_ts,
    two_tree_ts,
)

import reference
import tsls

NUM_THREADS = [0, 1, 4]

# Long enough for a thread to be scheduled, however busy the machine is.
TIMEOUT = 60


def viterbi_work(ts, repeats=4):
    """
    Return a list of (key, haplotype, recombination, mismatch, options)
    items of work, with different parameters for consecutive items.
    """
    A, present, _ = reference.node_states(ts, ALLELES)
    H = queries(ts, A, present) * repeats
    parameters = rate_parameters(ts.num_sites)
    work = []
    for j, h in enumerate(H):
        rho, mu, options = parameters[j % len(parameters)]
        work.append((j, h, rho, mu, options))
    return work


def repeated(work, repeats):
    """
    Return the items of work the specified number of times, with new keys.
    """
    return [(j, *item[1:]) for j, item in enumerate(work * repeats)]


def run_viterbi(viterbi, item):
    key, h, rho, mu, options = item
    return key, viterbi.run(h, rho, mu, **options)


def run_all(manager, function, work):
    """
    Return the results of the manager for the work, which are (key, value)
    tuples, as a list of the values in the order of the work.
    """
    results = dict(manager.run(function, work))
    assert list(sorted(results)) == [item[0] for item in work]
    return [results[item[0]] for item in work]


def worker_threads():
    return [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("tsls-match")
    ]


def two_tree_manager(num_threads):
    index = tsls.Index(two_tree_ts(), alleles=ALLELES)
    return tsls.ViterbiManager(index, num_threads=num_threads)


def max_pending(num_threads):
    """
    Return the largest number of items that a run takes from the work
    ahead of the results that have been consumed.
    """
    return max(2 * num_threads, 1)


def check_works(manager):
    """
    Check that the runs before left no match running, and that the manager
    runs matches.
    """
    assert manager._num_running == 0
    assert len(manager._idle) == len(manager._viterbis)
    work = viterbi_work(manager.index.ts)
    matches = run_all(manager, run_viterbi, work)
    viterbi = tsls.Viterbi(manager.index)
    for item, match in zip(work, matches):
        assert_matches_equal(match, run_viterbi(viterbi, item)[1])


@pytest.mark.parametrize("num_threads", NUM_THREADS)
class TestResults:
    @pytest.mark.parametrize("name", list(EXAMPLES))
    def test_viterbi(self, name, num_threads):
        ts = EXAMPLES[name]()
        index = tsls.Index(ts, alleles=ALLELES)
        work = viterbi_work(ts)
        with tsls.ViterbiManager(index, num_threads=num_threads) as manager:
            matches = run_all(manager, run_viterbi, work)
        for item, match in zip(work, matches):
            _, expected = run_viterbi(tsls.Viterbi(index), item)
            assert_matches_equal(match, expected)
            assert match.stats.mean_traceback_size == expected.stats.mean_traceback_size

    def test_viterbi_matrix(self, num_threads):
        ts = two_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        work = viterbi_work(ts)

        def run_match(viterbi, item):
            key, h, rho, mu, _ = item
            return key, viterbi.run_matrix(h, rho, mu)

        with tsls.ViterbiManager(index, num_threads=num_threads) as manager:
            matches = run_all(manager, run_match, work)
        for item, match in zip(work, matches):
            _, expected = run_match(tsls.Viterbi(index), item)
            assert_matches_equal(match.path, expected.path)
            x, y = match.matrix, expected.matrix
            for attr in ["normalisation_factor", "offsets", "nodes", "values", "flags"]:
                np.testing.assert_array_equal(getattr(x, attr), getattr(y, attr))

    def test_function_returns_none(self, num_threads):
        index = tsls.Index(single_tree_ts())
        with tsls.ViterbiManager(index, num_threads=num_threads) as manager:
            results = list(manager.run(lambda viterbi, item: None, range(10)))
        assert results == [None] * 10


@pytest.mark.parametrize("num_threads", NUM_THREADS)
class TestViterbis:
    def test_viterbi_for_each_thread(self, num_threads):
        ts = two_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        work = viterbi_work(ts)
        num_workers = max(num_threads, 1)
        # The first matches wait until every thread is running one, so that
        # as many Viterbis as there are threads are needed.
        barrier = threading.Barrier(num_workers)

        def run_match(viterbi, item):
            if item[0] < num_workers:
                barrier.wait(TIMEOUT)
            assert isinstance(viterbi, tsls.Viterbi)
            assert viterbi.index is index
            return item[0], viterbi

        with tsls.ViterbiManager(index, num_threads=num_threads) as manager:
            assert manager.index is index
            assert manager.num_threads == num_threads
            assert manager.total_memory == 0
            viterbis = run_all(manager, run_match, work)
            used = {id(viterbi): viterbi for viterbi in viterbis}
            assert len(used) == num_workers
            total_memory = sum(viterbi.total_memory for viterbi in used.values())
            assert manager.total_memory == total_memory
            assert manager.total_memory > 0

            # The Viterbis are kept for the next run.
            barrier.reset()
            viterbis = run_all(manager, run_match, work)
            assert {id(viterbi) for viterbi in viterbis} == set(used)

    def test_threads(self, num_threads):
        def run_match(viterbi, item):
            return threading.current_thread()

        with two_tree_manager(num_threads) as manager:
            threads = set(manager.run(run_match, range(20)))
            if num_threads == 0:
                assert threads == {threading.current_thread()}
                assert worker_threads() == []
            else:
                assert threads <= set(worker_threads())
                assert 1 <= len(worker_threads()) <= num_threads

    def test_match_impossible(self, num_threads):
        # A run that fails leaves the Viterbi ready for the next match.
        ts = single_tree_ts()
        index = tsls.Index(ts, alleles=ALLELES)
        impossible = np.full(ts.num_sites, 4, dtype=np.int8)
        work = viterbi_work(ts)

        def run_match(viterbi, item):
            with pytest.raises(tsls.MatchImpossible):
                viterbi.run(impossible, 0, 0)
            return run_viterbi(viterbi, item)

        with tsls.ViterbiManager(index, num_threads=num_threads) as manager:
            matches = run_all(manager, run_match, work)
        viterbi = tsls.Viterbi(index)
        for item, match in zip(work, matches):
            assert_matches_equal(match, run_viterbi(viterbi, item)[1])


@pytest.mark.parametrize("num_threads", NUM_THREADS)
class TestRun:
    def test_empty_work(self, num_threads):
        with two_tree_manager(num_threads) as manager:
            assert list(manager.run(run_viterbi, [])) == []
            assert manager.total_memory == 0
            check_works(manager)

    def test_work_is_consumed_lazily(self, num_threads):
        taken = []

        def work(ts):
            for item in viterbi_work(ts, repeats=1000):
                taken.append(threading.current_thread())
                yield item

        with two_tree_manager(num_threads) as manager:
            results = manager.run(run_viterbi, work(manager.index.ts))
            assert len(taken) == 0
            next(results)
            assert len(taken) == max_pending(num_threads)
            next(results)
            assert len(taken) == max_pending(num_threads) + 1
            results.close()
            assert len(taken) == max_pending(num_threads) + 1
            # The work is read in the calling thread.
            assert set(taken) == {threading.current_thread()}
            check_works(manager)

    def test_function_exception(self, num_threads):
        started = []

        def run_match(viterbi, item):
            started.append(item[0])
            if item[0] == 5:
                raise KeyError("item 5")
            return run_viterbi(viterbi, item)

        with two_tree_manager(num_threads) as manager:
            work = viterbi_work(manager.index.ts, repeats=1000)
            results = []
            with pytest.raises(KeyError, match="item 5"):
                for result in manager.run(run_match, work):
                    results.append(result)
            # The matches before the exception are returned, and no more
            # are started after it.
            assert len(results) < len(started)
            assert len(started) <= len(results) + max_pending(num_threads)
            if num_threads == 0:
                assert [key for key, _ in results] == [0, 1, 2, 3, 4]
            check_works(manager)

    def test_work_exception(self, num_threads):
        def work(ts):
            yield from viterbi_work(ts)[:3]
            raise KeyError("no more work")

        with two_tree_manager(num_threads) as manager:
            results = []
            with pytest.raises(KeyError, match="no more work"):
                for result in manager.run(run_viterbi, work(manager.index.ts)):
                    results.append(result)
            assert len(results) <= 3
            if num_threads == 0:
                assert [key for key, _ in results] == [0, 1, 2]
            check_works(manager)

    def test_work_not_iterable(self, num_threads):
        with two_tree_manager(num_threads) as manager:
            with pytest.raises(TypeError, match="iterable"):
                list(manager.run(run_viterbi, None))
            check_works(manager)

    def test_close_before_start(self, num_threads):
        with two_tree_manager(num_threads) as manager:
            results = manager.run(run_viterbi, viterbi_work(manager.index.ts))
            results.close()
            assert manager.total_memory == 0
            check_works(manager)

    def test_interleaved_runs(self, num_threads):
        with two_tree_manager(num_threads) as manager:
            work = viterbi_work(manager.index.ts)
            results = manager.run(run_viterbi, work)
            first = next(results)
            # A run that starts and ends while the first is in progress.
            matches = run_all(manager, run_viterbi, work)
            viterbi = tsls.Viterbi(manager.index)
            for item, match in zip(work, matches):
                assert_matches_equal(match, run_viterbi(viterbi, item)[1])
            rest = list(results)
            keys = sorted(key for key, _ in [first, *rest])
            assert keys == [item[0] for item in work]
            check_works(manager)


@pytest.mark.parametrize("num_threads", NUM_THREADS)
class TestClose:
    def check_closed(self, manager):
        assert worker_threads() == []
        assert manager.total_memory == 0
        with pytest.raises(RuntimeError, match="closed"):
            list(manager.run(run_viterbi, viterbi_work(manager.index.ts)))

    def test_context_manager(self, num_threads):
        with two_tree_manager(num_threads) as manager:
            check_works(manager)
            assert manager.total_memory > 0
            assert len(worker_threads()) >= min(num_threads, 1)
        self.check_closed(manager)

    def test_close(self, num_threads):
        manager = two_tree_manager(num_threads)
        check_works(manager)
        manager.close()
        self.check_closed(manager)
        # Closing again does nothing.
        manager.close()
        self.check_closed(manager)

    def test_close_unused(self, num_threads):
        with two_tree_manager(num_threads) as manager:
            pass
        self.check_closed(manager)

    def test_exception_in_block(self, num_threads):
        # The manager is closed while a run is in progress. It waits for
        # the matches that are running, and the others are not run.
        started = []
        ended = []

        def run_match(viterbi, item):
            started.append(item[0])
            result = run_viterbi(viterbi, item)
            ended.append(item[0])
            return result

        with pytest.raises(KeyError, match="in block"):
            with two_tree_manager(num_threads) as manager:
                work = viterbi_work(manager.index.ts, repeats=1000)
                results = manager.run(run_match, work)
                next(results)
                raise KeyError("in block")
        assert 1 <= len(started) <= max_pending(num_threads)
        assert sorted(started) == sorted(ended)
        self.check_closed(manager)
        # The run can be closed afterwards.
        results.close()
        self.check_closed(manager)


@pytest.fixture(scope="module")
def large_example():
    """
    An index and work for which the traceback of each match takes more than
    the block of memory that a Viterbi starts with. Returns the (index, work,
    expected, baseline, grown) tuple, where expected is the list of
    matches, and baseline and grown are the total_memory of a Viterbi before
    and after the matches.
    """
    ts = msprime.sim_ancestry(
        250,
        sequence_length=1e7,
        recombination_rate=1e-8,
        population_size=10_000,
        random_seed=1,
    )
    ts = msprime.sim_mutations(ts, rate=1e-8, random_seed=1)
    index = tsls.Index(ts)
    rng = np.random.default_rng(1)
    work = []
    for j in range(4):
        h = rng.integers(0, 2, size=ts.num_sites).astype(np.int8)
        work.append((j, h, 1e-2, 1e-2, {}))
    viterbi = tsls.Viterbi(index)
    baseline = viterbi.total_memory
    expected = []
    for item in work:
        expected.append(run_viterbi(viterbi, item)[1])
        viterbi._release_memory()
    expected.append(run_viterbi(viterbi, work[-1])[1])
    assert_matches_equal(expected.pop(), expected[-1])
    grown = viterbi.total_memory
    assert grown > baseline
    return index, work, expected, baseline, grown


def check_matches(matches, expected):
    for match, expected_match in zip(matches, expected, strict=True):
        assert_matches_equal(match, expected_match)


@pytest.mark.skipif(
    sys.platform == "win32", reason="Viterbi.total_memory is not available on Windows"
)
class TestMemoryLimit:
    def test_release_memory(self, large_example):
        index, work, expected, baseline, grown = large_example
        viterbi = tsls.Viterbi(index)
        viterbi._release_memory()
        assert viterbi.total_memory == baseline
        for _ in range(2):
            _, match = run_viterbi(viterbi, work[0])
            check_matches([match], expected[:1])
            assert viterbi.total_memory == grown
            viterbi._release_memory()
            assert viterbi.total_memory == baseline
            assert (
                match.stats.mean_traceback_size == expected[0].stats.mean_traceback_size
            )

    @pytest.mark.parametrize("memory_limit", [None, 2**40])
    def test_memory_is_kept_under_limit(self, large_example, memory_limit):
        index, work, expected, _, grown = large_example
        with tsls.ViterbiManager(index, memory_limit=memory_limit) as manager:
            assert manager.memory_limit == memory_limit
            for _ in range(2):
                check_matches(run_all(manager, run_viterbi, work), expected)
                assert manager.total_memory == grown

    @pytest.mark.parametrize("memory_limit", [0, 1, 4 * 2**20])
    def test_memory_is_released_over_limit(self, large_example, memory_limit):
        index, work, expected, baseline, grown = large_example
        assert memory_limit < grown
        memory = []

        def run_match(viterbi, item):
            # The memory was released before the match
            memory.append(viterbi.total_memory)
            return run_viterbi(viterbi, item)

        with tsls.ViterbiManager(index, memory_limit=memory_limit) as manager:
            check_matches(run_all(manager, run_match, work), expected)
            assert memory == [baseline] * len(work)
            assert manager.total_memory == baseline

    def test_limit_set_between_runs(self, large_example):
        # Memory kept by a run is released by the next match that starts
        # over the limit.
        index, work, expected, baseline, grown = large_example
        with tsls.ViterbiManager(index, memory_limit=2**40) as manager:
            check_matches(run_all(manager, run_viterbi, work), expected)
            assert manager.total_memory == grown
            manager.memory_limit = 0
            memory = list(
                manager.run(lambda viterbi, item: viterbi.total_memory, range(3))
            )
            assert memory == [baseline] * 3

    @pytest.mark.parametrize("memory_limit", [0, 1])
    def test_tiny_limit_runs_one_match_at_a_time(self, large_example, memory_limit):
        index, work, expected, baseline, _ = large_example
        num_threads = 4
        lock = threading.Lock()
        num_running = 0
        max_running = 0

        def run_match(viterbi, item):
            nonlocal num_running, max_running
            with lock:
                num_running += 1
                max_running = max(max_running, num_running)
            try:
                return run_viterbi(viterbi, item)
            finally:
                with lock:
                    num_running -= 1

        with tsls.ViterbiManager(
            index, num_threads=num_threads, memory_limit=memory_limit
        ) as manager:
            matches = run_all(manager, run_match, repeated(work, 3))
            check_matches(matches, expected * 3)
            assert max_running == 1
            assert 1 <= len(manager._viterbis) <= num_threads
            assert manager.total_memory == baseline * len(manager._viterbis)

    @pytest.mark.parametrize("blocks", [1.5, 2.5, 6])
    def test_threads_end_within_limit(self, large_example, blocks):
        # After a run, the Viterbis hold no more than the limit when it is
        # enough for the first block of each of them.
        index, work, expected, baseline, grown = large_example
        num_threads = 4
        memory_limit = int(blocks * grown)
        assert memory_limit > num_threads * baseline
        with tsls.ViterbiManager(
            index, num_threads=num_threads, memory_limit=memory_limit
        ) as manager:
            for _ in range(2):
                matches = run_all(manager, run_viterbi, repeated(work, 3))
                check_matches(matches, expected * 3)
                assert manager.total_memory <= memory_limit

    def test_exception_with_limit(self, large_example):
        # Matches waiting for memory are run when another raises an
        # exception, and none is left waiting.
        index, work, expected, _, _ = large_example

        def run_match(viterbi, item):
            if item[0] == 3:
                raise KeyError("item 3")
            return run_viterbi(viterbi, item)

        with tsls.ViterbiManager(index, num_threads=4, memory_limit=0) as manager:
            with pytest.raises(KeyError, match="item 3"):
                list(manager.run(run_match, repeated(work, 3)))
            assert manager._num_running == 0
            check_matches(run_all(manager, run_viterbi, work), expected)

    def test_close_with_limit(self, large_example):
        # Closing the manager waits for the matches waiting for memory.
        index, work, _, _, _ = large_example
        num_threads = 4
        started = []
        ended = []

        def run_match(viterbi, item):
            started.append(item[0])
            result = run_viterbi(viterbi, item)
            ended.append(item[0])
            return result

        with tsls.ViterbiManager(
            index, num_threads=num_threads, memory_limit=0
        ) as manager:
            results = manager.run(run_match, repeated(work, 3))
            next(results)
        assert num_threads <= len(started) <= max_pending(num_threads)
        assert sorted(started) == sorted(ended)
        assert worker_threads() == []
        assert manager.total_memory == 0


class TestBadArguments:
    def test_index(self):
        # A tskit tree sequence is not accepted, as an Index would be made
        # from it for each Viterbi.
        with pytest.raises(TypeError, match=r"tsls\.Index"):
            tsls.ViterbiManager(two_tree_ts())

    def test_num_threads(self):
        index = tsls.Index(two_tree_ts())
        with pytest.raises(ValueError, match="num_threads"):
            tsls.ViterbiManager(index, num_threads=-1)

    def test_memory_limit(self):
        index = tsls.Index(two_tree_ts())
        with pytest.raises(ValueError, match="memory_limit"):
            tsls.ViterbiManager(index, memory_limit=-1)

    def test_keyword_only(self):
        index = tsls.Index(two_tree_ts())
        with pytest.raises(TypeError):
            tsls.ViterbiManager(index, 4)
