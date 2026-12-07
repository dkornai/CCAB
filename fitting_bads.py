"""
Fitting the hyperparameters of the ideal observer to a participant's choices by maximum likelihood, with Bayesian Adaptive Direct Search
(BADS, Acerbi & Ma 2017; PyBADS, Singh & Acerbi 2024). See fitting.py for the model and the likelihood, which are shared with the Bayesian fit.

Objective
    BADS minimises the negative log-likelihood over θ on the unconstrained scale, within box bounds. The prior is not part of the objective.
    The likelihood is only estimated: each evaluation is the log of the mean likelihood across n_runs runs of the ideal observer, with noise that BADS is told about.
    The log of an unbiased estimate is biased downwards, by about half its variance, and this differs across θ (it is largest where the noise is large, e.g. at a low lapse rate).
    So BADS finds the maximum of a slightly different function from the likelihood, which approaches it as n_runs grows. Pseudo-marginal MH does not have this problem, as it
    only needs the likelihood estimate to be unbiased, whereas here n_runs needs to be large enough that the bias does not vary much around the maximum.

Multiple starts
    A single run of BADS finds a local optimum, so several runs are made from dispersed starting points. The values that BADS reports for its own solutions are selected to be high,
    so the solutions are compared by fresh likelihood estimates, from many runs of the ideal observer (final_log_likelihoods).

Spread across starts
    Maximum likelihood gives a point estimate. Solutions of different starts at similar likelihoods show how flat the likelihood is around its maximum, and include the variability
    of the optimiser. This is not a confidence interval.
"""
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from pybads import BADS
from scipy.special import logsumexp

import utils_sample
from experiment import CPP_BACKEND_ERROR
from fitting import Dataset, FitModel, log_likelihoods, run_log_likelihood


# Smallest noise reported to BADS, as the noise estimated from a few runs can be close to 0 by chance
MIN_NOISE_SD = 0.1

BLAS_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass(frozen=True)
class Bounds():
    """
    Bounds of the search on the unconstrained scale, each of shape [d].
    The hard bounds are never crossed. The plausible bounds only set the initial scale of the search, and the solution can lie outside them.
    """
    lower           : np.ndarray
    upper           : np.ndarray
    plausible_lower : np.ndarray
    plausible_upper : np.ndarray

    def at_bound(self, theta: np.ndarray, margin: float = 0.01) -> np.ndarray:
        """
        Whether each entry of θ is within the fraction margin of the range from a hard bound [d]
        """
        tolerance = margin * (self.upper - self.lower)
        return (theta < self.lower + tolerance) | (theta > self.upper - tolerance)


def prior_bounds(model: FitModel, hard_width: float = 5.0, plausible_width: float = 2.0) -> Bounds:
    """
    Bounds centred on the location of the prior of each free hyperparameter, with widths in units of its scale.
    The prior only sets the range of the search, as the objective does not depend on it.
    """
    return Bounds(
        lower=model.prior_loc - hard_width * model.prior_scale,
        upper=model.prior_loc + hard_width * model.prior_scale,
        plausible_lower=model.prior_loc - plausible_width * model.prior_scale,
        plausible_upper=model.prior_loc + plausible_width * model.prior_scale,
    )


def sample_starts(bounds: Bounds, n: int, seed: int | None = None) -> np.ndarray:
    """
    n starting points, uniform in the plausible box [n, d]
    """
    return np.random.default_rng(seed).uniform(bounds.plausible_lower, bounds.plausible_upper, size=(n, len(bounds.lower)))


@dataclass
class BadsFit():
    """
    Result of one run of BADS
    """
    names     : list[str]
    theta0    : np.ndarray # [d] starting point on the unconstrained scale
    theta     : np.ndarray # [d] solution on the unconstrained scale
    natural   : np.ndarray # [d] solution on the natural scale
    log_lik   : float      # BADS's estimate of the objective at the solution, see final_log_likelihoods for a comparable value
    converged : bool       # whether the run stopped on the size of its mesh or a lack of improvement, rather than on max_fun_evals
    n_evals   : int        # number of likelihood evaluations
    seconds   : float      # run time
    path      : np.ndarray # [n_iter + 1, d] position at the end of each iteration, then the solution, on the natural scale


def run_bads(
    model: FitModel,
    data: Dataset,
    theta0: np.ndarray,
    bounds: Bounds,
    N: int,
    n_thompson: int = 10,
    n_runs: int = 4,
    max_fun_evals: int | None = None,
    backend: str = "cpp",
    seed: int | None = None,
    ) -> BadsFit:
    """
    One run of BADS, see the module docstring.

    :param np.ndarray theta0: starting point on the unconstrained scale, moved into the plausible box if it is outside
    :param int N: number of particles of the ideal observer
    :param int n_thompson: number of Thompson samples per particle from which the ideal observer's action probabilities are estimated
    :param int n_runs: number of runs of the ideal observer averaged in each likelihood estimate. With at least 2, the noise of each estimate is given to BADS. With 1, BADS infers a single noise level.
    :param int max_fun_evals: budget of likelihood evaluations. If None, the default of BADS (500 d).
    :param int seed: seed for BADS and for the ideal observer (utils_sample.rng). If None, they are seeded from fresh OS entropy.
    """
    # Independent random streams for BADS and the ideal observer
    # (always reseeded, as copies of utils_sample.rng in worker processes would otherwise all draw the same random numbers)
    bads_seed, observer_seed = np.random.SeedSequence(seed).spawn(2)
    utils_sample.seed(observer_seed)

    specify_noise = n_runs > 1

    def objective(theta):
        agent_params, lapse = model.agent_params(theta)
        run_lls = np.array([run_log_likelihood(agent_params, lapse, data, N, n_thompson, model.n_actions, backend) for _ in range(n_runs)])
        nll = float(np.log(n_runs) - logsumexp(run_lls))
        if not specify_noise:
            return nll
        # The standard error of the mean log-likelihood, which is close to that of the log of the mean likelihood, and more stable with few runs
        return nll, max(float(run_lls.std(ddof=1) / np.sqrt(n_runs)), MIN_NOISE_SD)

    options = {"display": "off", "show_tips": False, "uncertainty_handling": True, "specify_target_noise": specify_noise, "random_seed": bads_seed}
    if max_fun_evals is not None:
        options["max_fun_evals"] = max_fun_evals

    x0 = np.clip(theta0, bounds.plausible_lower, bounds.plausible_upper)
    bads = BADS(objective, x0, bounds.lower, bounds.upper, bounds.plausible_lower, bounds.plausible_upper, options=options)

    start = time.time()
    result = bads.optimize()

    # An object array with the position of each iteration, in which an iteration without a recorded position is None.
    # The solution comes last, as for a noisy target it is chosen at the end of the run, and can differ from the last position.
    path = [theta for theta in bads.iteration_history["x"] if theta is not None] + [result.x]
    return BadsFit(
        names=model.names,
        theta0=x0,
        theta=np.asarray(result.x, dtype=float),
        natural=model.to_natural(result.x),
        log_lik=-float(result.fval),
        converged=bool(result.success),
        n_evals=int(result.func_count),
        seconds=time.time() - start,
        path=np.array([model.to_natural(theta) for theta in path]),
    )


@contextmanager
def worker_pool(n_workers: int, backend: str):
    """
    Pool of worker processes. Each worker uses one BLAS thread, as the Gaussian processes of BADS would otherwise oversubscribe the cores.
    The workers inherit the environment when they start, and only read these variables when they import numpy.
    """
    assert 1 <= n_workers <= mp.cpu_count(), "Number of workers is limited to the number of hardware threads"
    if backend == "cpp" and CPP_BACKEND_ERROR is not None: # fail before starting the workers
        raise RuntimeError(CPP_BACKEND_ERROR)

    previous = {variable: os.environ.get(variable) for variable in BLAS_THREAD_VARIABLES}
    os.environ.update({variable: "1" for variable in BLAS_THREAD_VARIABLES})
    try:
        # 'spawn' rather than 'fork', as forking a multithreaded process (e.g. a notebook kernel) can deadlock
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
            yield pool
    finally:
        for variable, value in previous.items():
            if value is None:
                del os.environ[variable]
            else:
                os.environ[variable] = value


def final_log_likelihoods(
    model: FitModel,
    thetas: np.ndarray,
    data: Dataset,
    N: int,
    n_workers: int,
    n_thompson: int = 10,
    n_runs: int = 200,
    backend: str = "cpp",
    seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
    """
    Fresh estimate of the log-likelihood at each θ from many runs of the ideal observer, and its standard error (delta method).

    :param np.ndarray thetas: [n_thetas, d] on the unconstrained scale
    :param int n_runs: number of runs of the ideal observer per θ
    :return tuple[np.ndarray, np.ndarray]: log-likelihoods and standard errors, each [n_thetas]
    """
    tiled = np.repeat(thetas, n_runs, axis=0)
    with worker_pool(n_workers, backend) as pool:
        futures = [
            pool.submit(log_likelihoods, model, batch, data, N, n_thompson, 1, backend, s)
            for batch, s in zip(np.array_split(tiled, n_workers), np.random.SeedSequence(seed).spawn(n_workers))
            ]
        run_lls = np.concatenate([f.result() for f in futures]).reshape(len(thetas), n_runs)

    likelihoods = np.exp(run_lls - run_lls.max(axis=1, keepdims=True))
    return logsumexp(run_lls, axis=1) - np.log(n_runs), likelihoods.std(axis=1, ddof=1) / likelihoods.mean(axis=1) / np.sqrt(n_runs)


@dataclass
class MultiStartFit():
    """
    Results of several runs of BADS on the same data, compared by fresh likelihood estimates
    """
    fits       : list[BadsFit]
    log_lik    : np.ndarray # [n_starts] fresh estimate of the log-likelihood at the solution of each run
    log_lik_se : np.ndarray # [n_starts] its standard error
    best       : int        # index of the run with the highest fresh estimate

    @property
    def theta(self) -> np.ndarray:
        """
        The maximum likelihood estimate, on the unconstrained scale [d]
        """
        return self.fits[self.best].theta


def fit_starts(
    model: FitModel,
    data: Dataset,
    theta0s: np.ndarray,
    bounds: Bounds,
    N: int,
    n_workers: int,
    n_thompson: int = 10,
    n_runs: int = 4,
    n_final_runs: int = 200,
    max_fun_evals: int | None = None,
    backend: str = "cpp",
    seed: int | None = None,
    ) -> MultiStartFit:
    """
    Run BADS from each starting point in parallel, with one run per worker process at a time, and compare the solutions by fresh likelihood estimates.

    :param np.ndarray theta0s: starting points [n_starts, d], on the unconstrained scale
    :param int n_workers: number of worker processes
    :param int n_final_runs: number of runs of the ideal observer per solution in the fresh likelihood estimates
    :param int seed: if given, run i is seeded with seed + i (reproducible), and the fresh estimates with seed + n_starts. Otherwise they are randomly seeded.
    """
    seeds = [None if seed is None else seed + i for i in range(len(theta0s))]

    with worker_pool(n_workers, backend) as pool:
        futures = [
            pool.submit(run_bads, model, data, theta0, bounds, N, n_thompson, n_runs, max_fun_evals, backend, s)
            for theta0, s in zip(theta0s, seeds)
            ]
        fits = [f.result() for f in futures]

    log_lik, log_lik_se = final_log_likelihoods(
        model, np.array([fit.theta for fit in fits]), data, N, n_workers, n_thompson, n_final_runs, backend, None if seed is None else seed + len(theta0s)
    )
    return MultiStartFit(fits=fits, log_lik=log_lik, log_lik_se=log_lik_se, best=int(np.argmax(log_lik)))
