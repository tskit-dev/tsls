"""Compare four matched pairs with saved predictions and timings from f4bae1f."""

import json
import sys
from pathlib import Path

import numpy as np

from score import PAIRS, write


def compare(n, mode, previous, typed, hap):
    name = f"{mode}{n}"
    records = [json.loads(line) for line in Path(name + ".log").read_text().splitlines()]
    assert len(records) == PAIRS
    rows = []
    for i, record in enumerate(records):
        assert (n, mode, i) == (record["n"], record["solver"], record["target"])
        path = Path("predictions") / f"{n}-{mode}-{i}.npz"
        with np.load(path) as new, np.load(previous / path) as old:
            assert set(new.files) == set(old.files)
            changed = tie = link_diff = None
            if mode == "diploid":
                het = typed & (hap[2 * i] + hap[2 * i + 1] == 1)
                a = old["haplotypes"][0, het]
                b = new["haplotypes"][0, het]
                different = np.diff(a != b)
                changed = np.sum(different)
                tie = np.max(abs(new["same_phase"][different] - 0.5), initial=0)
                link_diff = np.max(abs(new["same_phase"] - old["same_phase"]))
                delta = new["genotype_probabilities"] - old["genotype_probabilities"]
                dosage = delta[:, 1] + 2 * delta[:, 2]
            else:
                delta = new["probabilities"] - old["probabilities"]
                dosage = delta[:, :, 1].sum(axis=0)
            rows.append(
                dict(
                    n=n,
                    mode=mode,
                    target=i,
                    solve_s=record["wall"],
                    solve_cpu_s=record["cpu"],
                    index_s=record["index_wall"],
                    max_probability_diff=np.max(abs(delta)),
                    max_masked_dosage_diff=np.max(abs(dosage[~typed])),
                    max_normaliser_diff=np.max(
                        abs(old["normalisation_factor"] - new["normalisation_factor"])
                    ),
                    max_phase_probability_diff=link_diff,
                    changed_links=changed,
                    max_distance_from_tie=tie,
                )
            )
    return rows


previous = Path(sys.argv[1])
a = np.load("test.npz")
with np.load(previous / "test.npz") as old_data:
    for key in ["truth", "typed", "pos", "cm"]:
        assert np.array_equal(a[key], old_data[key])
rows = []
for n in map(int, sys.argv[2:]):
    for mode in ["diploid", "phased"]:
        rows.extend(compare(n, mode, previous, a["typed"], a["truth"].T))
write("revision_comparison", rows)
