"""Write phased donor and unphased query VCFs with shared allele encoding."""

import sys
import numpy as np
import tskit


def header(f, prefix, count):
    f.write(
        b'##fileformat=VCFv4.2\n##contig=<ID=20,length=63025521>\n##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
    )
    names = "".join(f"\t{prefix}{j}" for j in range(count))
    f.write(
        ("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT" + names + "\n").encode()
    )


n = int(sys.argv[1])
a = np.load("test.npz")
ts = tskit.load(f"{n}.trees")
assert np.array_equal(a["pos"], ts.sites_position)
truth = a["truth"][:, :8]
typed = a["typed"]
lookup = np.array([b"\t0|0", b"\t0|1", b"\t1|0", b"\t1|1"])
calls = np.array([b"\t0/0", b"\t0/1", b"\t1/1"])
with (
    open(f"ref{n}.vcf", "wb") as ref,
    open(f"gt{n}.vcf", "wb") as gt,
    open(f"ph{n}.vcf", "wb") as ph,
):
    header(ref, "R", n // 2)
    header(gt, "Q", truth.shape[1] // 2)
    header(ph, "Q", truth.shape[1] // 2)
    for i, v in enumerate(ts.variants()):
        base = f"20\t{int(v.position) + 1}\t.\t{v.alleles[0]}\t{v.alleles[1]}\t.\tPASS\t.\tGT".encode()
        g = v.genotypes
        ref.write(base + lookup[2 * g[::2] + g[1::2]].tobytes() + b"\n")
        if typed[i]:
            g = truth[i]
            gt.write(base + calls[g[::2] + g[1::2]].tobytes() + b"\n")
            ph.write(base + lookup[2 * g[::2] + g[1::2]].tobytes() + b"\n")
