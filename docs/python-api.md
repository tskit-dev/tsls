(sec_python_api)=

# Python API

```{eval-rst}
.. currentmodule:: tsls
```

## Matching

```{eval-rst}
.. autoclass:: tsls.Index

.. autoclass:: tsls.Viterbi(index, *, model="all_nodes")
    :members: run, run_matrix

.. autoclass:: tsls.ViterbiPath

.. autoclass:: tsls.PathSampler(index, *, model="all_nodes")
    :members: run

.. autoclass:: tsls.SampledPath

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

    The value of missing data in a haplotype.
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
