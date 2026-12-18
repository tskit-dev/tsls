"""Distributional checks for posterior draws, including the labelled phase law."""

import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import tskit
from test_diploid import enumerate_phase
from test_models import changing_forest_ts

import reference
import tsls


@pytest.fixture
def forest():
    ts = changing_forest_ts(np.random.default_rng(42), 16, 8)
    return tsls.Index(ts, alleles=["A", "C"])


@pytest.fixture
def pair():
    t = tskit.TableCollection(4)
    t.nodes.add_row(flags=1, time=0)
    t.nodes.add_row(flags=1, time=1)
    t.edges.add_row(0, 4, 1, 0)
    for j in range(4):
        t.sites.add_row(j, "0")
        t.mutations.add_row(j, 0, "1")
    return tsls.Index(t.tree_sequence())


def same_path(a, b):
    for key in ["parent", "left", "right", "matched_haplotype"]:
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))


class TestUnphased:
    @pytest.mark.parametrize("model", reference.MODELS)
    @pytest.mark.parametrize("hets", [0, 1, 3, 4, 5])
    def test_exact(self, forest, model, hets):
        states = reference.node_states(forest.ts, ["A", "C"])
        g = np.full(16, -1)
        g[2:4] = [0, 2]
        g[::3][:hets] = 1
        r = np.linspace(0.05, 0.4, 16)
        mu = np.where(g < 0, 0, 0.1)
        gp, same, ll = enumerate_phase(states, g, r, mu, model)
        sampler = tsls.DiploidPathSampler(forest, model=model)
        draws = sampler.run_many(g, r, mu, num_draws=768, seed=913)
        assert draws[0].log_likelihood == pytest.approx(ll)
        one = sampler.run(g, r, mu, seed=913)
        for x, y in zip(one.paths, draws[0].paths, strict=True):
            same_path(x, y)
        h = np.array([x.haplotypes for x in draws])
        assert np.all(h[:, :, g < 0] == -1)
        assert np.all(h.sum(axis=1)[:, g >= 0] == g[g >= 0])
        if hets:
            assert h[:, 0, g == 1].mean() == pytest.approx(0.5, abs=0.07)
            links = np.diff(h[:, 0, g == 1], axis=1) == 0
            np.testing.assert_allclose(links.mean(axis=0), same, atol=0.07)
        hidden = np.array(
            [x.paths[0].matched_haplotype + x.paths[1].matched_haplotype for x in draws]
        )
        for k in range(3):
            np.testing.assert_allclose(
                (hidden[:, g < 0] == k).mean(axis=0), gp[g < 0, k], atol=0.08
            )

    @pytest.mark.parametrize("method", ["links", "merges"])
    @pytest.mark.parametrize("rank", [1, 2, 4, 8])
    def test_labelled_probabilities(self, pair, method, rank):
        sampler = tsls.DiploidPathSampler(pair)
        score = tsls.PathSampler(pair)
        args = ([1] * 4, 0.7, 0.25)
        outcomes = {}
        for seed in range(800):
            draw = sampler.propose(*args, rank=rank, method=method, seed=seed)
            h, k = draw.haplotypes
            mass = sum(score.run(x, 0.7, 0.25, seed=1).log_likelihood for x in (h, k))
            assert (
                draw.log_importance_weight + draw.log_phase_probability
                == pytest.approx(mass)
            )
            outcomes[tuple(h)] = draw
            if len(outcomes) == 16:
                break
        assert set(outcomes) == set(itertools.product([0, 1], repeat=4))
        q = np.exp([d.log_phase_probability for d in outcomes.values()])
        weights = np.exp([d.log_importance_weight for d in outcomes.values()])
        assert q.sum() == pytest.approx(1)
        assert q @ weights == pytest.approx(
            np.exp(sampler.run(*args, seed=8).log_likelihood)
        )

    def test_impossible_proposal(self, pair):
        sampler = tsls.DiploidPathSampler(pair)
        for seed in range(1000):
            draw = sampler.propose([1] * 4, 0, 0, rank=1, seed=seed)
            if draw.paths is None:
                assert draw.log_importance_weight == -np.inf
                break
        else:
            pytest.fail("No unsupported orientation proposed")

    def test_validation(self, forest):
        s = tsls.DiploidPathSampler(forest)
        with pytest.raises(ValueError, match="12 heterozygotes"):
            s.run([1] * 16, 0.1, 0.1, seed=1)
        with pytest.raises(ValueError, match="power"):
            s.propose([1] * 16, 0.1, 0.1, rank=3, seed=1)
        with pytest.raises(ValueError, match="method"):
            s.propose([1] * 16, 0.1, 0.1, method="other", seed=1)
        with pytest.raises(OverflowError):
            s.run([0] * 16, 0.1, 0.1, seed=-1)
        with pytest.raises(ValueError, match="positive"):
            s.run_many([0] * 16, 0.1, 0.1, num_draws=0, seed=1)

    def test_concurrent(self, forest):
        def sample(seed):
            sampler = tsls.DiploidPathSampler(forest)
            return sampler.propose([1] * 16, 0.2, 0.1, seed=seed)

        with ThreadPoolExecutor(4) as pool:
            result = list(pool.map(sample, range(16)))
        for seed, draw in enumerate(result):
            other = sample(seed)
            np.testing.assert_array_equal(draw.haplotypes, other.haplotypes)
            same_path(draw.paths[0], other.paths[0])
