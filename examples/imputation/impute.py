"""
Impute the untyped alleles of the targets of a dataset (see prepare.py)
with the forward and backward algorithms of tsls.

The recombination probability at a site is 1 - exp(-scale * d), where d is
the genetic distance from the site before it, in Morgans. tsls divides a
recombination between all the nodes of the tree sequence, so the scale is
the rate per Morgan of choosing a node again at random, not of switching
to a different haplotype of the panel.
"""

import json
import pathlib
import resource
import time

import click
import numpy as np
import pandas as pd
import tsls

import evaluate
import posterior
import prepare


def recombination(genetic_map, position, scale):
    """
    Return the recombination probability at each of the sites with the
    specified positions, for the HapMap genetic map at the specified path.
    """
    genetic_position = tsls.read_genetic_map(genetic_map, position)
    probability = np.zeros(len(position))
    probability[1:] = 1 - np.exp(-scale * np.diff(genetic_position))
    return probability


def typed_haplotypes(truth, typed):
    """
    Return the haplotypes with the alleles of the untyped sites missing.
    """
    H = truth.astype(np.int8)
    H[:, ~typed] = tsls.MISSING_DATA
    return H


def individual_rows(num_haplotypes, num_individuals):
    """
    Return the rows of both haplotypes of the specified number of
    individuals, spread evenly over the haplotypes, which are in pairs.
    """
    individuals = np.linspace(
        0, num_haplotypes // 2, num_individuals, endpoint=False
    ).astype(int)
    return np.sort(np.concatenate([2 * individuals, 2 * individuals + 1]))


def floats(text):
    return [float(value) for value in text.split(",")]


dataset_argument = click.argument(
    "dataset", type=click.Path(exists=True, path_type=pathlib.Path)
)
genetic_map_argument = click.argument(
    "genetic_map", type=click.Path(exists=True, path_type=pathlib.Path)
)
threads_option = click.option(
    "--threads",
    default=0,
    show_default=True,
    help="With the matrices, each thread holds those of a haplotype: about "
    "135 KB per site",
)
method_option = click.option(
    "--method",
    type=click.Choice(["sweep", "matrices"]),
    default="sweep",
    show_default=True,
    help="Sum the probabilities with a tsls.AlleleProbabilities, which stores neither "
    "matrix, or from the matrices of a tsls.Forward and a tsls.Backward",
)


@click.group()
def cli():
    pass


@cli.command()
@dataset_argument
@genetic_map_argument
@click.argument("output", type=click.Path(path_type=pathlib.Path))
@click.option("--scales", default="100,1000,3000,10000,30000", show_default=True)
@click.option("--mismatches", default="1e-6,1e-4", show_default=True)
@click.option(
    "--num-individuals",
    default=10,
    show_default=True,
    help="The number of target individuals, spread evenly over the targets",
)
@click.option(
    "--ancestors-only",
    is_flag=True,
    help="Take the sample nodes out of the panel, leaving tsinfer's ancestors",
)
@threads_option
@method_option
def grid(
    dataset,
    genetic_map,
    output,
    scales,
    mismatches,
    num_individuals,
    ancestors_only,
    threads,
    method,
):
    """
    Impute some of the targets with each recombination scale and mismatch
    probability, and write a row for each to the OUTPUT csv file: the mean
    log likelihood and leave-one-out score per haplotype (see
    posterior.impute), which need no truth, and the scores against the
    truth.
    """
    panel, _, truth, _, typed, panel_count = prepare.load_dataset(dataset)
    rows = individual_rows(len(truth), num_individuals)
    ts = panel
    if ancestors_only:
        ts = prepare.make_panel(panel, panel.samples())
    truth = truth[rows]
    H = typed_haplotypes(truth, typed)
    print(f"{len(rows)} haplotypes, {ts.num_sites} sites", flush=True)
    results = []
    for scale in floats(scales):
        r = recombination(genetic_map, ts.sites_position, scale)
        for mismatch in floats(mismatches):
            before = time.perf_counter()
            P, log_likelihood, log_leave_one_out, stats = posterior.impute(
                ts,
                H,
                r,
                mismatch,
                window_size=ts.num_sites,
                num_threads=threads,
                method=method,
            )
            elapsed = time.perf_counter() - before
            scores = evaluate.score_classes(
                truth, P[:, :, 1], typed, panel_count, panel.num_samples
            ).set_index("minor allele count")
            results.append(
                {
                    "scale": scale,
                    "mismatch": mismatch,
                    "log likelihood": np.mean(log_likelihood),
                    "leave one out": np.mean(log_leave_one_out),
                    "r2": scores.r2["all"],
                    "r2 2-5": scores.r2["2-5"],
                    "r2 6-20": scores.r2["6-20"],
                    "r2 21 to 1%": scores.r2["21 to 1%"],
                    "r2 1-5%": scores.r2["1-5%"],
                    "r2 5-50%": scores.r2["5-50%"],
                    "wrong": scores.wrong["all"],
                    "forward values": stats["forward_values"] / stats["sites"],
                    "backward values": stats["backward_values"] / stats["sites"],
                    "seconds": elapsed,
                }
            )
            print(results[-1], flush=True)
            pd.DataFrame(results).to_csv(output, index=False)
    print(pd.DataFrame(results).to_markdown(index=False, floatfmt=".4g"))


@cli.command()
@dataset_argument
@genetic_map_argument
@click.option("--scale", required=True, type=float)
@click.option("--mismatch", required=True, type=float)
@click.option("--window-size", default=4000, show_default=True)
@click.option("--margins", default="0,1000,2000,4000,8000", show_default=True)
@click.option("--num-individuals", default=2, show_default=True)
@threads_option
@method_option
def margins(
    dataset,
    genetic_map,
    scale,
    mismatch,
    window_size,
    margins,
    num_individuals,
    threads,
    method,
):
    """
    Compare the probabilities from windows of sites with each margin with
    those from a single run over all of the sites, for some of the targets.
    """
    panel, _, truth, _, typed, _ = prepare.load_dataset(dataset)
    rows = individual_rows(len(truth), num_individuals)
    H = typed_haplotypes(truth[rows], typed)
    r = recombination(genetic_map, panel.sites_position, scale)
    whole, whole_ll, _, _ = posterior.impute(
        panel,
        H,
        r,
        mismatch,
        window_size=panel.num_sites,
        num_threads=threads,
        method=method,
    )
    results = []
    for margin in [int(value) for value in margins.split(",")]:
        P, log_likelihood, _, _ = posterior.impute(
            panel,
            H,
            r,
            mismatch,
            window_size=window_size,
            margin=margin,
            num_threads=threads,
            method=method,
        )
        difference = np.abs(P - whole)
        results.append(
            {
                "margin": margin,
                "largest difference": np.max(difference),
                "mean difference": np.mean(difference),
                "fraction over 0.01": np.mean(difference > 0.01),
                "log likelihood difference": np.max(np.abs(log_likelihood - whole_ll)),
            }
        )
        print(results[-1], flush=True)
    print(pd.DataFrame(results).to_markdown(index=False, floatfmt=".3g"))


@cli.command()
@dataset_argument
@genetic_map_argument
@click.argument("output", type=click.Path(path_type=pathlib.Path))
@click.option("--scale", required=True, type=float)
@click.option("--mismatch", required=True, type=float)
@threads_option
@method_option
def run(dataset, genetic_map, output, scale, mismatch, threads, method):
    """
    Impute all the target haplotypes, with all the sites in one window, and
    write the probability of the derived allele of each at each site to the
    OUTPUT npz file, with the statistics of the run in a json file beside
    it.
    """
    panel, _, truth, _, typed, _ = prepare.load_dataset(dataset)
    H = typed_haplotypes(truth, typed)
    r = recombination(genetic_map, panel.sites_position, scale)
    before = time.perf_counter()
    P, log_likelihood, log_leave_one_out, stats = posterior.impute(
        panel,
        H,
        r,
        mismatch,
        window_size=panel.num_sites,
        num_threads=threads,
        method=method,
    )
    stats["elapsed_time"] = time.perf_counter() - before
    # The largest resident memory of the process, which Linux gives in KiB
    stats["max_memory"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    # The typed alleles are observed, so they should be the more probable
    observed = truth[:, typed] == 1
    stats["typed_agreement"] = float(np.mean((P[:, typed, 1] > 0.5) == observed))
    stats.update(
        scale=scale,
        mismatch=mismatch,
        threads=threads,
        haplotypes=len(H),
        method=method,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        probability=P[:, :, 1],
        log_likelihood=log_likelihood,
        log_leave_one_out=log_leave_one_out,
    )
    with open(output.with_suffix(".json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    cli()
