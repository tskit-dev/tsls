# Changelog

## Unreleased

- Viterbi matching can now condition on the copying nodes immediately
  outside a given window with the optional `left_parent` and `right_parent`
  arguments (issue #54).
- Add `log_likelihood` and `LogLikelihood` to compute haploid log likelihoods
  without storing a forward matrix or applying a numerical floor.
- Speed up diploid imputation and reduce replay memory by storing only donor
  values for leaves. Phased imputation uses the same compact replay log.
- Use deferred subtree updates and block replay for phased and rank-limited
  diploid imputation across all panel sizes and ranks. Phased imputation
  preserves zero emissions, so incompatible observations can now raise
  `MatchImpossible` where a numerical floor previously gave positive weight.
  Rounding can affect phase calls at ties.
- Reduce diploid checkpoint memory for all models and accelerate missing
  stretches under the conserving model. Floating-point rounding can change
  hard phase calls at ties.

## [0.1.0a1] - 2026-12-06

Initial alpha release
