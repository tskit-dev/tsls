"""
Allele probabilities from the forward and backward matrices of tsls, and
imputation with them.

The product of the forward and backward values of a node at a site is the
probability that the site was copied from the node. The probability of an
allele at the site is the sum of these over the nodes that have the allele
there. A tsls.CompressedMatrix stores a value for few of the nodes, and
every other node has the value of its nearest ancestor that has one, so
the sum is taken over the stored nodes, weighted by the number of nodes
that take their value from each.
"""

import concurrent.futures
import threading
import time

import numba
import numpy as np
import tskit
import tsls


@numba.njit(nogil=True, cache=True)
def _allele_probabilities(
    num_nodes,
    sequence_length,
    edges_left,
    edges_right,
    edges_parent,
    edges_child,
    insertion_order,
    removal_order,
    sites_position,
    ancestral_allele,
    mutation_offsets,
    mutations_node,
    mutations_parent,
    mutations_allele,
    num_alleles,
    f_offsets,
    f_nodes,
    f_values,
    b_offsets,
    b_nodes,
    b_values,
):
    num_sites = len(sites_position)
    num_edges = len(edges_left)
    P = np.zeros((num_sites, num_alleles))
    total = np.zeros(num_sites)
    parent = np.full(num_nodes, -1, dtype=np.int32)
    # The number of nodes in the subtree below each node, including itself
    size = np.ones(num_nodes, dtype=np.int64)
    # The nodes with a forward or a backward value at a site, and the nodes
    # of its mutations, are listed. in_list is the site at which each node
    # was last listed, so that nothing is cleared between sites, and slot
    # is its place in the list. The rest of the state is per place.
    in_list = np.full(num_nodes, -1, dtype=np.int64)
    slot = np.zeros(num_nodes, dtype=np.int32)
    node = np.zeros(num_nodes, dtype=np.int32)
    has_f = np.zeros(num_nodes, dtype=np.bool_)
    has_b = np.zeros(num_nodes, dtype=np.bool_)
    f_value = np.zeros(num_nodes)
    b_value = np.zeros(num_nodes)
    # The nearest listed ancestor, the number of listed children that have
    # not been added to the node yet, the probability below the node, and
    # the number of nodes below its listed children.
    ancestor = np.zeros(num_nodes, dtype=np.int32)
    pending = np.zeros(num_nodes, dtype=np.int32)
    mass = np.zeros(num_nodes)
    size_below = np.zeros(num_nodes, dtype=np.int64)
    stack = np.zeros(num_nodes, dtype=np.int32)

    j = 0
    k = 0
    left = 0.0
    site = 0
    while j < num_edges or left < sequence_length:
        while k < num_edges and edges_right[removal_order[k]] == left:
            e = removal_order[k]
            k += 1
            c = edges_child[e]
            u = edges_parent[e]
            parent[c] = -1
            while u != -1:
                size[u] -= size[c]
                u = parent[u]
        while j < num_edges and edges_left[insertion_order[j]] == left:
            e = insertion_order[j]
            j += 1
            c = edges_child[e]
            u = edges_parent[e]
            parent[c] = u
            while u != -1:
                size[u] += size[c]
                u = parent[u]
        right = sequence_length
        if j < num_edges:
            right = min(right, edges_left[insertion_order[j]])
        if k < num_edges:
            right = min(right, edges_right[removal_order[k]])

        while site < num_sites and sites_position[site] < right:
            # List the nodes. A node with no parent and no children is not
            # in the tree, and is not a copying state.
            n = 0
            for i in range(f_offsets[site], f_offsets[site + 1]):
                u = f_nodes[i]
                if parent[u] == -1 and size[u] == 1:
                    continue
                if in_list[u] != site:
                    in_list[u] = site
                    slot[u] = n
                    node[n] = u
                    has_f[n] = False
                    has_b[n] = False
                    n += 1
                f_value[slot[u]] = f_values[i]
                has_f[slot[u]] = True
            for i in range(b_offsets[site], b_offsets[site + 1]):
                u = b_nodes[i]
                if parent[u] == -1 and size[u] == 1:
                    continue
                if in_list[u] != site:
                    in_list[u] = site
                    slot[u] = n
                    node[n] = u
                    has_f[n] = False
                    has_b[n] = False
                    n += 1
                b_value[slot[u]] = b_values[i]
                has_b[slot[u]] = True
            for m in range(mutation_offsets[site], mutation_offsets[site + 1]):
                u = mutations_node[m]
                if parent[u] == -1 and size[u] == 1:
                    continue
                if in_list[u] != site:
                    in_list[u] = site
                    slot[u] = n
                    node[n] = u
                    has_f[n] = False
                    has_b[n] = False
                    n += 1

            # Find the nearest listed ancestor of each listed node
            for s in range(n):
                pending[s] = 0
                mass[s] = 0
                size_below[s] = 0
            for s in range(n):
                a = parent[node[s]]
                while a != -1 and in_list[a] != site:
                    a = parent[a]
                if a == -1:
                    ancestor[s] = -1
                else:
                    ancestor[s] = slot[a]
                    pending[slot[a]] += 1

            # A node with no value has the value of its nearest listed
            # ancestor that has one, as do the nodes between them.
            for s in range(n):
                a = s
                while a != -1 and not has_f[a]:
                    a = ancestor[a]
                if a == -1:
                    raise ValueError("Node in tree with no forward value")
                value = f_value[a]
                a = s
                while not has_f[a]:
                    f_value[a] = value
                    has_f[a] = True
                    a = ancestor[a]
                a = s
                while a != -1 and not has_b[a]:
                    a = ancestor[a]
                if a == -1:
                    raise ValueError("Node in tree with no backward value")
                value = b_value[a]
                a = s
                while not has_b[a]:
                    b_value[a] = value
                    has_b[a] = True
                    a = ancestor[a]

            # Sum the probability below each listed node, from the leaves
            # of the listed nodes upwards: the nodes below a node that are
            # not below one of its listed children have its values.
            top = 0
            for s in range(n):
                if pending[s] == 0:
                    stack[top] = s
                    top += 1
            while top > 0:
                top -= 1
                s = stack[top]
                u = node[s]
                mass[s] += f_value[s] * b_value[s] * (size[u] - size_below[s])
                a = ancestor[s]
                if a == -1:
                    total[site] += mass[s]
                else:
                    mass[a] += mass[s]
                    size_below[a] += size[u]
                    pending[a] -= 1
                    if pending[a] == 0:
                        stack[top] = a
                        top += 1

            # The nodes below a mutation have its allele, apart from the
            # nodes below the mutations under it.
            ancestral = total[site]
            for m in range(mutation_offsets[site], mutation_offsets[site + 1]):
                u = mutations_node[m]
                if parent[u] == -1 and size[u] == 1:
                    continue
                below = mass[slot[u]]
                P[site, mutations_allele[m]] += below
                p = mutations_parent[m]
                if p == -1:
                    ancestral -= below
                else:
                    P[site, mutations_allele[p]] -= below
            P[site, ancestral_allele[site]] += ancestral
            site += 1
        left = right
    return P, total


def tree_arrays(index):
    """
    Return the tuple of arrays that allele_probabilities needs from the
    tree sequence and the alleles of the specified tsls.Index. They are the
    same for every haplotype, so make them once for an index.
    """
    ts = index.ts
    tables = ts.tables
    sites = tables.sites
    mutations = tables.mutations
    alleles = index.alleles
    ancestral_state = np.array(
        tskit.unpack_strings(sites.ancestral_state, sites.ancestral_state_offset),
        dtype=object,
    )
    derived_state = np.array(
        tskit.unpack_strings(mutations.derived_state, mutations.derived_state_offset),
        dtype=object,
    )
    # The index of each state among the alleles of its site
    ancestral_allele = np.argmax(alleles == ancestral_state[:, np.newaxis], axis=1)
    mutations_allele = np.argmax(
        alleles[mutations.site] == derived_state[:, np.newaxis], axis=1
    )
    mutation_offsets = np.searchsorted(mutations.site, np.arange(ts.num_sites + 1))
    return (
        ts.num_nodes,
        ts.sequence_length,
        tables.edges.left,
        tables.edges.right,
        tables.edges.parent,
        tables.edges.child,
        tables.indexes.edge_insertion_order,
        tables.indexes.edge_removal_order,
        sites.position,
        ancestral_allele,
        mutation_offsets,
        mutations.node,
        mutations.parent,
        mutations_allele,
        alleles.shape[1],
    )


def allele_probabilities(arrays, forward, backward):
    """
    Return the (P, total) tuple for the forward and backward matrices of a
    haplotype. P has a row for each site and a column for each allele of
    the index: the probability that the site was copied from a node with
    the allele. total is the sum of each row, which is 1 up to rounding.

    :param arrays: The value of tree_arrays for the index.
    :param tsls.CompressedMatrix forward: The forward matrix.
    :param tsls.CompressedMatrix backward: The backward matrix.
    """
    return _allele_probabilities(
        *arrays,
        forward.offsets,
        forward.nodes,
        forward.values,
        backward.offsets,
        backward.nodes,
        backward.values,
    )


def site_windows(num_sites, window_size, margin):
    """
    Return the list of (start, end, cut_start, cut_end) tuples of the
    windows over the sites. The windows [start, end) cover the sites, and
    each is run on the sites [cut_start, cut_end), which has a margin on
    each side of it.
    """
    windows = []
    for start in range(0, num_sites, window_size):
        end = min(start + window_size, num_sites)
        windows.append(
            (start, end, max(start - margin, 0), min(end + margin, num_sites))
        )
    return windows


def cut_sites(ts, start, end):
    """
    Return the tree sequence cut down to the sites [start, end), with the
    same nodes.
    """
    position = ts.sites_position
    left = 0 if start == 0 else position[start]
    right = ts.sequence_length if end == ts.num_sites else position[end]
    cut = ts.keep_intervals([[left, right]], simplify=False, record_provenance=False)
    assert cut.num_sites == end - start
    return cut


def emitted_probabilities(Q, mismatch, num_alleles):
    """
    Return the probability of each allele of the haplotype itself at each
    site, given the probability Q[k, a] that site k was copied from a node
    with allele a: the haplotype has the allele of the node it copies with
    probability 1 - (A - 1) mismatch, and each of the other A - 1 alleles
    of the site with probability mismatch.
    """
    match = 1 - (num_alleles - 1) * mismatch
    P = match[:, np.newaxis] * Q + mismatch * (1 - Q)
    P[np.arange(Q.shape[1]) >= num_alleles[:, np.newaxis]] = 0
    return P


def leave_one_out(Q, h, mismatch, num_alleles):
    """
    Return the (sites, probability) tuple of the sites at which the
    haplotype h has an allele, and the probability of that allele given the
    alleles of h at all the other sites.

    Q[k, a] is the probability that site k was copied from a node with
    allele a, given all of h. Without the allele o observed at the site,
    the probability of a is in proportion to Q[k, a] / e(o | a), where
    e(o | a) is the probability of observing o when copying a. The
    probability of o is the sum of these times e(o | a), normalised:
    1 / (Q[k, o] / match + (1 - Q[k, o]) / mismatch).
    """
    sites = np.flatnonzero(h != tsls.MISSING_DATA)
    q = np.clip(Q[sites, h[sites]], 0, 1)
    match = 1 - (num_alleles[sites] - 1) * mismatch
    return sites, 1 / (q / match + (1 - q) / mismatch)


def _matrix_probabilities(forward, backward, arrays, h, r, mismatch):
    """
    Return the (Q, total, normalisation_factor, times, values) tuple for
    the haplotype from the matrices of the tsls.Forward and tsls.Backward:
    the values of allele_probabilities, the normalisation factor of each
    site, the seconds taken by the forward and backward algorithms and the
    sums, and the numbers of forward and backward values stored.
    """
    before = time.perf_counter()
    fm = forward.run(h, r, mismatch)
    forward_time = time.perf_counter() - before
    before = time.perf_counter()
    bm = backward.run(h, r, mismatch, fm.normalisation_factor)
    backward_time = time.perf_counter() - before
    before = time.perf_counter()
    Q, total = allele_probabilities(arrays, fm, bm)
    sum_time = time.perf_counter() - before
    return (
        Q,
        total,
        fm.normalisation_factor,
        (forward_time, backward_time, sum_time),
        (len(fm.values), len(bm.values)),
    )


def _sweep_probabilities(sweep, h, r, mismatch):
    """
    As _matrix_probabilities, from the tsls.AlleleProbabilities, which sums the
    probabilities in two passes without storing either matrix. Its time is
    given as that of the forward algorithm, and it does not say how many
    values it stored.
    """
    before = time.perf_counter()
    Q, normalisation_factor = sweep.run(h, r, mismatch)
    elapsed = time.perf_counter() - before
    return Q, np.sum(Q, axis=1), normalisation_factor, (elapsed, 0.0, 0.0), (0, 0)


def _make_worker(index, method):
    """
    Return what a thread runs the method with: the (tsls.Forward,
    tsls.Backward) tuple for the matrices, and a tsls.AlleleProbabilities otherwise.
    """
    if method == "matrices":
        return tsls.Forward(index), tsls.Backward(index)
    return tsls.AlleleProbabilities(index)


def _run(function, work, index, method, num_threads):
    """
    Return an iterator over the values of function(worker, item) for the
    items of work, run in the specified number of threads. Each thread has
    a worker of its own (see _make_worker).
    """
    if num_threads == 0:
        worker = _make_worker(index, method)
        for item in work:
            yield function(worker, item)
    else:
        local = threading.local()

        def run(item):
            if not hasattr(local, "worker"):
                local.worker = _make_worker(index, method)
            return function(local.worker, item)

        with concurrent.futures.ThreadPoolExecutor(num_threads) as executor:
            futures = [executor.submit(run, item) for item in work]
            for future in concurrent.futures.as_completed(futures):
                yield future.result()


def impute(
    ts,
    H,
    recombination,
    mismatch,
    *,
    window_size=10_000,
    margin=2_000,
    num_threads=0,
    alleles=None,
    method="matrices",
):
    """
    Impute the missing alleles of the haplotypes against the tree sequence
    and return the (P, log_likelihood, log_leave_one_out, stats) tuple.

    The forward and backward algorithms run on every site, in windows of
    window_size sites with margin more sites on each side, whose values
    are discarded. With the method "matrices" the probabilities are summed
    from the matrices of a tsls.Forward and a tsls.Backward. With "sweep"
    they are those of a tsls.AlleleProbabilities, which gives the same probabilities
    without storing the matrices.

    - P[j, k, a] is the probability that haplotype j has allele a at site
      k, given its observed alleles (see emitted_probabilities).
    - log_likelihood[j] is the log of the probability of the observed
      alleles of haplotype j, given that the copying path survives. tsls's
      forward likelihood is the probability of the alleles and of
      surviving, times the match probability at each missing site, so this
      is its ratio to the forward likelihood of a haplotype with every
      site missing, times the match probabilities of the observed sites.
    - log_leave_one_out[j] is the sum over the observed sites of haplotype
      j of the log of the probability of the allele, given the alleles at
      the other sites (see leave_one_out).
    - stats is a dictionary of the totals over the runs: the time in
      seconds of the forward and backward algorithms and of the allele
      probabilities, the number of forward and backward values stored,
      and the number of sites they were stored for. The sweep gives one
      time, as the forward time, and no numbers of values.

    :param tskit.TreeSequence ts: The tree sequence.
    :param H: The haplotypes: an int8 array with a row for each one.
    :param recombination: An array of the recombination probability at each
        site.
    :param float mismatch: The mismatch probability, which is above zero.
    :param alleles: The alleles of the tsls.Index. The default is tskit's
        numbering.
    :param str method: "matrices" or "sweep".
    """
    if method not in ("matrices", "sweep"):
        raise ValueError("The method is matrices or sweep")
    H = np.asarray(H, dtype=np.int8)
    num_haplotypes = H.shape[0]
    log_likelihood = np.zeros(num_haplotypes)
    log_leave_one_out = np.zeros(num_haplotypes)
    # With tskit's numbering, the number of alleles is only known for the
    # sites of a window, so P gets wider if a later window has more.
    P = np.zeros((num_haplotypes, ts.num_sites, 2), dtype=np.float32)
    stats = {
        "forward_time": 0.0,
        "backward_time": 0.0,
        "sum_time": 0.0,
        "forward_values": 0,
        "backward_values": 0,
        "sites": 0,
    }
    for start, end, cut_start, cut_end in site_windows(
        ts.num_sites, window_size, margin
    ):
        index = tsls.Index(cut_sites(ts, cut_start, cut_end), alleles=alleles)
        arrays = tree_arrays(index)
        r = np.ascontiguousarray(recombination[cut_start:cut_end])
        core = slice(start - cut_start, end - cut_start)
        window_num_alleles = index.num_alleles
        num_alleles = window_num_alleles[core].astype(np.int64)
        log_match = np.log(1 - (num_alleles - 1) * mismatch)
        extra = index.alleles.shape[1] - P.shape[2]
        if extra > 0:
            P = np.pad(P, ((0, 0), (0, 0), (0, extra)))
        # The forward likelihood of a haplotype with every site missing
        nothing = np.full(cut_end - cut_start, tsls.MISSING_DATA, dtype=np.int8)
        if method == "sweep":
            factor = tsls.AlleleProbabilities(index).run(nothing, r, mismatch)[1]
        else:
            matrix = tsls.Forward(index).run(nothing, r, mismatch)
            factor = matrix.normalisation_factor
        log_survival = np.sum(np.log(factor[core]))

        def run(
            worker,
            j,
            arrays=arrays,
            r=r,
            core=core,
            num_alleles=num_alleles,
            log_match=log_match,
            log_survival=log_survival,
            cut_start=cut_start,
            cut_end=cut_end,
        ):
            h = np.ascontiguousarray(H[j, cut_start:cut_end])
            if method == "sweep":
                result = _sweep_probabilities(worker, h, r, mismatch)
            else:
                result = _matrix_probabilities(*worker, arrays, h, r, mismatch)
            Q, total, normalisation_factor, times, values = result
            if not np.allclose(total, 1, rtol=1e-6):
                raise ValueError("Copying probabilities do not sum to 1")
            Q = np.clip(Q[core] / total[core, np.newaxis], 0, 1)
            num_sites = len(h)
            h = h[core]
            sites, probability = leave_one_out(Q, h, mismatch, num_alleles)
            ll = (
                np.sum(np.log(normalisation_factor[core]))
                - log_survival
                + np.sum(log_match[sites])
            )
            return (
                j,
                emitted_probabilities(Q, mismatch, num_alleles),
                float(ll),
                float(np.sum(np.log(probability))),
                times,
                (*values, num_sites),
            )

        for j, window_P, ll, loo, times, counts in _run(
            run, range(num_haplotypes), index, method, num_threads
        ):
            P[j, start:end, : window_P.shape[1]] = window_P
            log_likelihood[j] += ll
            log_leave_one_out[j] += loo
            stats["forward_time"] += times[0]
            stats["backward_time"] += times[1]
            stats["sum_time"] += times[2]
            stats["forward_values"] += counts[0]
            stats["backward_values"] += counts[1]
            stats["sites"] += counts[2]
    return P, log_likelihood, log_leave_one_out, stats
