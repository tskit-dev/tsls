(sec_python_api)=

# Python API

```{eval-rst}
.. currentmodule:: tsls
```

## Running an algorithm once

Each function runs an algorithm on one haplotype or diploid genotype
vector against a tree sequence. It builds the {class}`tsls.Index` and the
working memory of the algorithm for the one run. For repeated runs use
the classes below.

```{eval-rst}
.. autofunction:: tsls.viterbi

.. autofunction:: tsls.viterbi_matrix

.. autofunction:: tsls.log_likelihood

.. autofunction:: tsls.sample_path

.. autofunction:: tsls.forward

.. autofunction:: tsls.backward

.. autofunction:: tsls.allele_probabilities

.. autofunction:: tsls.diploid
```

## Matching

```{eval-rst}
.. autoclass:: tsls.Index

.. autoclass:: tsls.Viterbi(index, *, model="all_nodes")
    :members: run, run_matrix

.. autoclass:: tsls.LogLikelihood(index, *, model="all_nodes")
    :members: run

.. autoclass:: tsls.PathSampler(index, *, model="all_nodes")
    :members: run

.. autoclass:: tsls.Path

.. autoclass:: tsls.ViterbiStats
    :members:

.. autoclass:: tsls.Forward(index, *, model="all_nodes")
    :members: run

.. autoclass:: tsls.Backward(index, *, model="all_nodes")
    :members: run

.. autoclass:: tsls.AlleleProbabilities(index, *, model="all_nodes")
    :members: run

.. autoclass:: tsls.ViterbiManager
    :members: run, close

.. py:data:: MISSING_DATA
    :value: -1

    The value of missing data in a haplotype or genotype vector.
```

## Diploid imputation and phasing

Build an index once for a biallelic reference. For a reference with
states "0" and "1", use explicit allele indices so that counts always
refer to "1", including at sites where "1" is ancestral.

```python
index = tsls.Index(ts, alleles=["0", "1"])
algorithm = tsls.Diploid(index, model="conserving")
r = tsls.recombination_probabilities(1e-8, ts.sites_position)
result = algorithm.run(genotypes, r, mismatch=0.01)
dosage = result.dosage
```

Here `genotypes` has one entry per site, with -1 for sites to impute.
Both rates apply independently to each homolog. The `rank` argument
limits the number of pairs of donor vectors kept in each direction.
Use a positive power of two, for example `rank=1`, `rank=4` (the default)
or `rank=8`. Each doubling keeps one more phase choice explicit and can
double the space for donor vectors. See {ref}`sec_diploid_rank` for
the assumptions behind the approximation and {ref}`sec_diploid_checkpoints`
for how the solver trades extra forward steps for lower memory use.

```{eval-rst}
.. autoclass:: tsls.Diploid(index, *, model="all_nodes")
    :members: run

.. autoclass:: tsls.DiploidPathSampler
    :members: run, run_many, propose

.. autoclass:: tsls.DiploidPathResult

.. autoclass:: tsls.DiploidPathProposal

.. autoclass:: tsls.DiploidResult
    :members: dosage, log_likelihood
```

## Compressed matrices

```{eval-rst}
.. autoclass:: tsls.CompressedMatrix
    :members: log_likelihood, get_site, decode
```

## Recombination probabilities

```{eval-rst}
.. autofunction:: tsls.recombination_probabilities

.. autofunction:: tsls.read_genetic_map
```

(sec_python_api_model)=

## The likelihood model

See {ref}`sec_likelihood_model` for the models and pruning assumptions,
and for the number of nodes that goes with each model.

```{eval-rst}
.. autofunction:: tsls.switch_odds

.. autofunction:: tsls.recombination_probability

.. autofunction:: tsls.mismatch_odds

.. autofunction:: tsls.mismatch_probability

.. autofunction:: tsls.path_threshold

.. py:data:: THRESHOLD_TOLERANCE
    :value: 1e-9

    The default relative reduction that :func:`tsls.path_threshold` applies.
```

## Exceptions

```{eval-rst}
.. py:exception:: MatchImpossible

    No path through the tree sequence has a likelihood above zero for the
    haplotype, with the recombination and mismatch probabilities given.

.. py:exception:: LibraryError

    An error in the tsls or tskit C library.
```
