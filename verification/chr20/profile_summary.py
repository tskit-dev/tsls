"""Combine measurements for the fourth diploid or its two separate haplotypes."""

import csv
import json
import subprocess
import sys
from pathlib import Path


def report(label, sort):
    command = [
        "sudo",
        "-n",
        "perf",
        "report",
        "--stdio",
        "--no-children",
        "-g",
        "none",
        "-t,",
        "--sort",
        sort,
        "-i",
        f"perf/{label}.data",
    ]
    for row in csv.reader(subprocess.check_output(command, text=True).splitlines()):
        if row and row[0].strip().endswith("%"):
            yield [
                float(row[0].strip().rstrip("%")),
                *[x.strip().removeprefix("[.] ") for x in row[1:-1]],
            ]


def profile(n, mode):
    label = f"{mode}{n}"
    stats = {}
    with open(f"perf/{label}.stat") as f:
        for row in csv.reader(f):
            if len(row) > 4:
                assert float(row[4]) >= 99
                stats[row[2]] = int(row[0])
    repeats = {10: 6, 100: 3}.get(n, 1)
    if n >= 10000:
        record = json.loads(Path(label + ".log").read_text().splitlines()[3])
        assert record["target"] == 3
        seconds = record["wall"]
    else:
        timing = Path(f"perf/{label}.log").read_text().splitlines()[1]
        seconds = float(timing.split()[1]) / repeats
    cycles = stats["cycles:u"] / repeats
    ins = stats["instructions:u"] / repeats
    misses = stats["cache-misses:u"] / repeats
    return dict(
        n=n,
        mode=mode,
        repeats=repeats,
        seconds=seconds,
        cycles=cycles,
        instructions=ins,
        cache_misses=misses,
        ipc=ins / cycles,
        mpki=1000 * misses / ins,
    )


sizes = list(map(int, sys.argv[1:]))
rows = [profile(n, mode) for n in sizes for mode in ["diploid", "phased"]]
with open("profile.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
for sort, out in [("symbol", "functions"), ("symbol,srcline", "hotspots")]:
    with open(out + ".csv", "w") as f:
        lines = csv.writer(f, lineterminator="\n")
        lines.writerow(
            ["n", "mode", "cycle_pct", "symbol"] + ([] if sort == "symbol" else ["line"])
        )
        for row in rows:
            n, mode = row["n"], row["mode"]
            for pct, *fields in report(f"{mode}{n}", sort):
                if pct >= 1:
                    lines.writerow([n, mode, pct, *fields])
