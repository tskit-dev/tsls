"""Score matched phased and unphased chromosome 20 experiments."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import tskit

PAIRS = 4


def read_beagle(label, hap, typed, positions, ref, alt, phased):
    """Check all alleles and typed genotypes, retaining AP1/AP2 in input order."""
    phase = np.zeros((PAIRS, len(typed)), dtype=np.int8)
    dosage = np.empty_like(phase, dtype=float)
    prob = np.empty_like(hap, dtype=float) if phased else None
    with gzip.open(label + ".vcf.gz", "rt") as f:
        for line in f:
            if line.startswith("#CHROM"):
                assert line.split()[9:] == [f"Q{i}" for i in range(PAIRS)]
                break
        for j, (line, p) in enumerate(zip(f, positions, strict=True)):
            fields = line.split()
            assert len(fields) == 9 + PAIRS
            assert fields[0] == "20" and int(fields[1]) == p + 1
            assert fields[3:5] == [chr(ref[j]), chr(alt[j])]
            assert fields[8] == ("GT:DS:AP1:AP2" if phased else "GT:DS")
            assert ("IMP" in fields[7].split(";")) == (not typed[j])
            for i, call in enumerate(fields[9:]):
                gt, ds, *ap = call.split(":")
                left, right = map(int, gt.split("|"))
                dosage[i, j] = float(ds)
                phase[i, j] = left
                if typed[j]:
                    assert left + right == hap[2 * i, j] + hap[2 * i + 1, j]
                if phased:
                    prob[2 * i : 2 * i + 2, j] = list(map(float, ap))
    if phased:
        assert np.array_equal(prob[:, typed], hap[:, typed])
        assert np.max(abs(prob[::2] + prob[1::2] - dosage)) < 0.011
    return dict(phase=phase, dosage=dosage, prob=prob)


def read_tsls(n, mode, typed, hap):
    dosage = []
    phase = []
    prob = []
    stats = [
        json.loads(line) for line in Path(f"{mode}{n}.log").read_text().splitlines()
    ]
    assert len(stats) == PAIRS
    for i, record in enumerate(stats):
        assert (record["target"], record["n"], record["solver"]) == (i, n, mode)
        with np.load(f"predictions/{n}-{mode}-{i}.npz") as result:
            if mode == "phased":
                p = result["probabilities"]
                prob.extend(p[:, :, 1])
                d = p[:, :, 1].sum(axis=0)
            else:
                p = result["genotype_probabilities"]
                d = p[:, 1] + 2 * p[:, 2]
                h = result["haplotypes"]
                phase.append(h[0])
                assert np.array_equal(
                    h[:, typed].sum(0), hap[2 * i : 2 * i + 2, typed].sum(0)
                )
            assert np.allclose(p.sum(-1), 1) and p.min() >= -1e-9
            dosage.append(d)
            err = d[~typed] - hap[2 * i : 2 * i + 2, ~typed].sum(0)
            assert np.isclose(np.sqrt(np.mean(err**2)), record["rmse"])
    return dict(
        phase=np.array(phase),
        dosage=np.array(dosage),
        prob=np.array(prob) if prob else None,
    )


def timing(label):
    wall, rss, user, system = map(float, Path(label + ".time").read_text().split())
    return dict(wall_s=wall, peak_mib=rss / 1024, cpu_s=user + system)


def scores(pred, hap, typed, weights):
    truth = hap[::2] + hap[1::2]
    d = pred["dosage"]
    p = pred["prob"]
    phased = p is not None
    if phased:
        assert p.shape == hap.shape and p.min() >= -1e-9 and p.max() <= 1 + 1e-9
    else:
        assert np.allclose(d[:, typed], truth[:, typed])
    assert d.shape == truth.shape and d.min() >= -1e-9 and d.max() <= 2 + 1e-9
    x = (p if phased else d)[:, ~typed]
    y = (hap if phased else truth)[:, ~typed]
    error = x - y
    x = x - x.mean(0)
    y = y - y.mean(0)
    rows = []
    for i in range(PAIRS):
        s = slice(2 * i, 2 * i + 2) if phased else slice(i, i + 1)
        het = typed & (truth[i] == 1)
        row = dict(
            target=i,
            hidden=error[s].size,
            sse=np.sum(error[s] ** 2),
            dosage_sse=np.sum((d[i, ~typed] - truth[i, ~typed]) ** 2),
            xy=np.sum(x[s] * y[s]),
            xx=np.sum(x[s] ** 2),
            yy=np.sum(y[s] ** 2),
            links=None,
            switches=None,
        )
        if not phased:
            flipped = pred["phase"][i, het] != hap[2 * i, het]
            row.update(
                links=len(flipped) - 1, switches=np.count_nonzero(np.diff(flipped))
            )
        rows.append(row)

    def total(key):
        return weights @ np.array([r[key] for r in rows])

    metrics = dict(
        rmse=np.sqrt(total("sse") / total("hidden")),
        dosage_rmse=np.sqrt(total("dosage_sse") / np.sum(~typed) / PAIRS),
        centered_r2=total("xy") ** 2 / (total("xx") * total("yy")),
    )
    if not phased:
        metrics["ser_pct"] = 100 * total("switches") / total("links")
    return rows, metrics


def intervals(metrics):
    out = {}
    for k, values in metrics.items():
        out[k] = values[0]
        out[k + "_low"], out[k + "_high"] = np.percentile(values[1:], [2.5, 97.5])
    return out


def write(name, rows):
    with open(name + ".csv", "w") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    data = np.load("test.npz")
    typed = data["typed"]
    hap = data["truth"].T[: 2 * PAIRS]
    small = tskit.load("10.trees")
    assert small.num_mutations == small.num_sites
    assert np.array_equal(small.sites_position, data["pos"])
    ref = small.tables.sites.ancestral_state
    alt = small.tables.mutations.derived_state
    rng = np.random.default_rng(2026)
    weights = rng.multinomial(PAIRS, [1 / PAIRS] * PAIRS, 10000)
    weights = np.vstack([np.ones(PAIRS), weights])
    targets = []
    summary = []
    paired = []
    for n in map(int, sys.argv[1:]):
        for mode in ["diploid", "phased"]:
            estimates = {}
            phased = mode == "phased"
            count = 2 * PAIRS if phased else PAIRS
            for method in ["tsls", "beagle"]:
                export = dict(wall_s=0, peak_mib=0)
                if method == "beagle":
                    label = ("phased_beagle" if phased else "beagle") + str(n)
                    export = timing(f"export{n}")
                    pred = read_beagle(label, hap, typed, data["pos"], ref, alt, phased)
                else:
                    label = f"{mode}{n}"
                    pred = read_tsls(n, mode, typed, hap)
                rows, estimates[method] = scores(pred, hap, typed, weights)
                info = dict(n=n, mode=mode, method=method)
                targets.extend({**info, **row} for row in rows)
                t = timing(label)
                summary.append(
                    dict(
                        **info,
                        processed=count,
                        inference_per_target_s=t["wall_s"] / count,
                        total_per_target_s=(t["wall_s"] + export["wall_s"]) / count,
                        links=None if phased else sum(r["links"] for r in rows),
                        switches=None if phased else sum(r["switches"] for r in rows),
                        hidden=sum(r["hidden"] for r in rows),
                        **intervals(estimates[method]),
                        **t,
                        export_s=export["wall_s"],
                        total_s=t["wall_s"] + export["wall_s"],
                        total_mib=max(t["peak_mib"], export["peak_mib"]),
                    )
                )
                print(label, summary[-1]["rmse"], flush=True)
            diff = {k: v - estimates["beagle"][k] for k, v in estimates["tsls"].items()}
            paired.append(dict(n=n, mode=mode, **intervals(diff)))
    write("targets", targets)
    write("summary", summary)
    write("paired", paired)


if __name__ == "__main__":
    main()
