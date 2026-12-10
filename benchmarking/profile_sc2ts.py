"""
Run tsls Viterbi on sc2ts queries, for profiling and comparing builds.

The queries are those of bench.py's sc2ts workloads (a spread of the
110 scaling queries), matched against an sc2ts ARG with the sc2ts model
(num_mismatches = 3, weight_by_n=False) and optionally the k-mismatch
threshold. Prints, for each query, the time, a hash of the path, the
path's model log likelihood and the run's statistics, as JSON.

    uv run python profile_sc2ts.py data/subargs/sc2ts_bench_n100000.trees --k 1
"""

import hashlib
import json
import pathlib
import time

import click
import numpy as np

import bench
import matcher
import queries


@click.command()
@click.argument("ts_path")
@click.option("--k", "mismatch_threshold", type=int, default=None)
@click.option("--queries", "query_ids", default=None)
@click.option("--repeats", type=int, default=1)
@click.option("--sparse-min-sites", type=int, default=None)
@click.option("--model", "likelihood_model", default=None, help="The tsls model")
def main(
    ts_path, mismatch_threshold, query_ids, repeats, sparse_min_sites, likelihood_model
):
    path = pathlib.Path(ts_path)
    workload = bench.sc2ts_workload(
        "sc2ts",
        str(path.relative_to("data")),
        10,
        mismatch_threshold=mismatch_threshold,
    )
    ts, H, _, ids, model = bench.load_workload(pathlib.Path("data"), workload)
    if query_ids is not None:
        ids = [int(q) for q in query_ids.split(",")]
    m = bench.make_matcher(
        ts,
        model,
        mismatch_threshold=mismatch_threshold,
        likelihood_model=likelihood_model,
    )
    num_alleles = matcher.site_num_alleles(ts, model["alleles"])
    mu = np.full(ts.num_sites, model["mu"])
    for qid in ids:
        h = H[qid].astype(np.int8)
        start, end = queries.query_window(H, qid)
        for _ in range(repeats):
            viterbi = m.make_viterbi()
            before = time.perf_counter()
            match = m.viterbi(viterbi, h, start, end, sparse_min_sites=sparse_min_sites)
            seconds = time.perf_counter() - before
            left, matched = match.left, match.matched_haplotype
            digest = hashlib.md5()
            for array in [left, match.right, match.parent, matched]:
                digest.update(np.ascontiguousarray(array).tobytes())
            log_likelihood = matcher.model_path_log_likelihood(
                h,
                matched,
                left[::-1],
                ts.sites_position,
                start,
                end,
                rho=m.recombination,
                mu=mu,
                n=m.num_nodes,
                num_alleles=num_alleles,
                parent=match.parent[::-1],
                spans=m.spans,
            )
            row = {
                "query": qid,
                "time": round(seconds, 4),
                "segments": len(left),
                "path": digest.hexdigest()[:12],
                "log_likelihood": log_likelihood,
                "sparse_sites": match.stats.num_sparse_sites,
                "mean_values": round(match.stats.mean_num_values, 1),
                "updated": round(match.stats.mean_num_updated, 1),
                "delta": round(match.stats.mean_delta_size, 2),
                "memory_mib": round(viterbi.total_memory / 2**20, 1),
            }
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
