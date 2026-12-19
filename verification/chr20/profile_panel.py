"""Replay a target for perf with tree loading and index construction excluded."""

import os
import signal
import sys
import time

import numpy as np
import tskit

import tsls

n, repeats, target = map(int, sys.argv[1:4])
mode = sys.argv[4]
ts = tskit.load(f"{n}.trees")
data = np.load("test.npz")
truth = data["truth"][:, 2 * target : 2 * target + 2].T
calls = np.where(data["typed"], truth.sum(0) if mode == "diploid" else truth, -1).astype(
    np.int8
)
cm = data["cm"]
rho = -np.expm1(-np.diff(cm, prepend=cm[0]) * 400 / n)
index = tsls.Index(ts)
cls = tsls.Diploid if mode == "diploid" else tsls.AlleleProbabilities
alg = cls(index, model="conserving")
print(
    n,
    ts.num_nodes,
    ts.num_edges,
    index.num_tree_nodes.mean(),
    index.num_tree_nodes.max(),
    flush=True,
)
os.kill(os.getpid(), signal.SIGSTOP)
start = time.monotonic()
for _ in range(repeats):
    if mode == "diploid":
        alg.run(calls, rho, 0.0005, rank=4)
    else:
        for h in calls:
            alg.run(h, rho, 0.0005)
print("seconds", time.monotonic() - start, flush=True)
os._exit(0)
