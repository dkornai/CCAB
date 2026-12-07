"""
Tests of the parametrisation of the fitted hyperparameters in fitting.py
"""
import numpy as np
import pytest

import utils_sample
from fitting import Dataset, FitModel, FreeParam, log_likelihood, run_action_log_probs
from models_context import jCRP
from models_obs_rew import ConjugateBernoulli, ConjugateGaussianInvGam

BASE_PARAMS = {
    "type_context": jCRP,
    "hyp_context":  {'gamma': 0.1, 'alpha': 0.5},
    "type_obs":     ConjugateGaussianInvGam,
    "hyp_obs":      {'mu0': np.array([0.0, 0.0]), 'kappa0': 0.1, 'alpha0': 2.0, 'beta0': 1.0},
    "type_rew":     ConjugateBernoulli,
    "hyp_rew":      {'alpha0': np.full(4, 0.05), 'beta0': np.full(4, 0.5)},
}
MEAN_CONCENTRATION = [FreeParam("hyp_rew.mean", "logit"), FreeParam("hyp_rew.concentration", "log"), FreeParam("lapse", "logit")]
PSEUDO_COUNTS = [FreeParam("hyp_rew.alpha0", "log"), FreeParam("hyp_rew.beta0", "log"), FreeParam("lapse", "logit")]


def test_mean_and_concentration_set_the_pseudo_counts():
    model = FitModel(BASE_PARAMS, MEAN_CONCENTRATION)
    params, lapse = model.agent_params(model.to_unconstrained({"hyp_rew.mean": 0.2, "hyp_rew.concentration": 0.5, "lapse": 0.03}))

    np.testing.assert_allclose(params["hyp_rew"]["alpha0"], np.full(4, 0.1))
    np.testing.assert_allclose(params["hyp_rew"]["beta0"], np.full(4, 0.4))
    assert lapse == pytest.approx(0.03)
    # The hyperparameters that are not free, and base_params itself, are left as they are
    assert params["hyp_context"] == BASE_PARAMS["hyp_context"]
    np.testing.assert_array_equal(BASE_PARAMS["hyp_rew"]["alpha0"], np.full(4, 0.05))


def test_same_likelihood_as_the_equivalent_pseudo_counts():
    rng = np.random.default_rng(0)
    data = Dataset(observations=rng.standard_normal((20, 2)), actions=rng.integers(4, size=20), rewards=rng.integers(2, size=20).astype(float))

    model_mc = FitModel(BASE_PARAMS, MEAN_CONCENTRATION)
    model_pc = FitModel(BASE_PARAMS, PSEUDO_COUNTS)
    theta_mc = model_mc.to_unconstrained({"hyp_rew.mean": 0.2, "hyp_rew.concentration": 0.5, "lapse": 0.03})
    theta_pc = model_pc.to_unconstrained({"hyp_rew.alpha0": 0.1, "hyp_rew.beta0": 0.4, "lapse": 0.03})

    utils_sample.seed(1)
    ll_mc = log_likelihood(model_mc, theta_mc, data, N=20, n_thompson=2, backend="python")
    utils_sample.seed(1)
    ll_pc = log_likelihood(model_pc, theta_pc, data, N=20, n_thompson=2, backend="python")

    assert ll_mc == pytest.approx(ll_pc)


@pytest.mark.parametrize("free_params", [
    [FreeParam("hyp_rew.mean", "logit")],                                                                      # without the concentration
    [FreeParam("hyp_rew.concentration", "log")],                                                               # without the mean
    [FreeParam("hyp_rew.mean", "logit"), FreeParam("hyp_rew.concentration", "log"), FreeParam("hyp_rew.alpha0", "log")],  # both ways at once
])
def test_invalid_reward_prior_parameters_are_rejected(free_params):
    with pytest.raises(AssertionError):
        FitModel(BASE_PARAMS, free_params)


def test_action_log_probs_match_the_log_likelihood():
    rng = np.random.default_rng(0)
    data = Dataset(observations=rng.standard_normal((20, 2)), actions=rng.integers(4, size=20), rewards=rng.integers(2, size=20).astype(float))
    model = FitModel(BASE_PARAMS, MEAN_CONCENTRATION)
    theta = model.to_unconstrained({"hyp_rew.mean": 0.2, "hyp_rew.concentration": 0.5, "lapse": 0.03})
    agent_params, lapse = model.agent_params(theta)

    utils_sample.seed(1)
    log_probs = run_action_log_probs(agent_params, lapse, data, N=20, n_thompson=2, backend="python")
    utils_sample.seed(1)
    ll = log_likelihood(model, theta, data, N=20, n_thompson=2, backend="python")

    assert log_probs.shape == (20, 4)
    np.testing.assert_allclose(np.exp(log_probs).sum(axis=1), 1.0)
    assert log_probs[np.arange(20), data.actions].sum() == pytest.approx(ll)
