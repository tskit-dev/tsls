# Profiling the chromosome 20 solves

![CPU counters across reference panel sizes](profile.png)

## Revision comparison

The solver in `a8fa95e` skips redundant affine transformations during
subtree updates. Each profile uses the fourth individual from the
[main experiment](README.md). The diploid task uses rank four.
The phased task runs both haplotypes independently.

## Fourth target at 100,000 haplotypes

| Task | Revision | Instructions (billions) | IPC | Misses per 1,000 instructions |
|---|---|---:|---:|---:|
| Diploid | f4bae1f | 3,399 | 1.35 | 7.92 |
| Diploid | a8fa95e | 2,024 | 1.53 | 11.75 |
| Phased pair | f4bae1f | 411 | 0.55 | 47.66 |
| Phased pair | a8fa95e | 404 | 0.58 | 42.06 |

The diploid solver retired 40% fewer instructions. Total cache misses
also fell, from 26.9 to 23.8 billion. The higher rate per thousand
instructions reflects the larger drop in instructions. The share of
cycles attributed to `arg_apply` fell from 29.5% to 15.0%. The largest
remaining diploid costs were composing affine transformations
(`arg_compose`, 18.3%) and calculating overlaps (`arg_cross`, 16.1%).

The phased pair retired only 1.6% fewer instructions. Its leading
symbols were `arg_compose` (17.4%), `arg_pull_node` (10.2%) and
`arg_open` (9.5%). Cache misses rose from 17.2 to 42.1 per thousand
instructions between 10,000 and 100,000 on the new build. This suggests
investigating memory locality for haploid inference.

The fourth diploid ran in 373 seconds, down from 760 seconds. The
previous profile overlapped another workload, so use the full four-target
batch for the main speed comparison. Perf reported no lost samples
in either new 100,000 recording.

## Interpreting the files

* [profile.csv](profile.csv) reports user-mode counts per **pair**,
  the fourth target in both modes. Haploid counts cover two independent
  solves. The accuracy plots divide batch time by eight haplotypes, so
  they use a different denominator. These profiles exclude initial
  loading and index construction.
* [functions.csv](functions.csv) and [hotspots.csv](hotspots.csv) show
  exclusive cycle samples at or above 1% by symbol and by source line.
  Compiler inlining and sampling skid limit line-level attribution.
  CPU counters are generic perf events on this VM, not direct measures
  of memory bandwidth. Other jobs shared the host.
* [revision_comparison.csv](revision_comparison.csv) compares the new
  predictions with the stored arrays from `f4bae1f` for every individual.
  It records maximum absolute differences and counts changed phase links
  between consecutive typed heterozygotes. The distance from a tie is the
  largest absolute deviation of the new same-phase probability from 0.5
  on changed links. The new driver records indexing once per batch.
  That time is repeated in its four rows.
* Baseline [profiles](previous/f4bae1f/profile.csv) and
  [batch results](previous/f4bae1f/summary.csv) are preserved.
  See [speedup.csv](speedup.csv) for end-to-end comparisons with the
  same timing boundaries.

## Reproduction

Use the [benchmark environment](README.md#reproduction) and run from
scratch space. Linux perf 7.0.14 required elevated privileges to attach
on this host. The scripts use `sudo -n perf` for the profiler only.
They leave inference unprivileged.

For the measurements above, enable profiling in the main batches with
`PROFILE=1`. At 10,000 and 100,000, the script attaches after the third
prediction and samples until process exit, so the profile can include
final output and teardown and omit a fraction of a second at startup.
The reported solve time comes from the fourth target's log.
Smaller panels use separate replays of the same target. They pause
after index construction, attach perf stat and 199 Hz user-cycle
sampling, then resume. Measurements at 10 and 100 average six and
three solves respectively to collect enough samples.

```bash
for mode in diploid phased; do
    PROFILE=1 bash "$D/run.sh" "$mode" $sizes
    bash "$D/profile.sh" "$mode" 10 100 1000
done
python "$D/profile_summary.py" $sizes
python "$D/profile_plot.py"
```

With the earlier predictions directory and test.npz in
OLD, run `python "$D/compare.py" "$OLD" $sizes` to regenerate the
revision comparison. Raw perf recordings and large inputs stay local.
