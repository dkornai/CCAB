"""
Fitting the hyperparameters of the ideal observer to a participant's choices, by pseudo-marginal Metropolis-Hastings.

The data are the observations o_{1:T} shown to the participant, the actions a_{1:T} they took, and the rewards r_{1:T} they received.
The participant is modelled as the ideal observer seeing o_t without sensory noise, which with a lapse rate ε chooses an action uniformly at random.

Likelihood
    The ideal observer is stochastic (particles sample latent states and contexts, and are resampled), so its internal state z_t is latent:

        p(a_{1:T} | o, r, θ) = 𝔼_z[ Π_t p(a_t | z_t, θ) ],     p(a_t | z_t, θ) = (1 - ε) P_IO(a_t | z_t) + ε / n_actions

    where z evolves given the participant's own o_t, a_t, r_t. One run of the ideal observer draws one trajectory z, so the product along a run is
    an unbiased estimate of the likelihood, as is its mean across independent runs. P_IO(a_t | z_t) is itself estimated without bias,
    from n_thompson Thompson samples per particle (action_log_probs).

Metropolis-Hastings
    As the likelihood is only estimated, after burn-in the estimate for the current θ is kept and never recomputed (pseudo-marginal MH, Andrieu & Roberts 2009).
    The chain then targets the exact posterior over θ whatever the noise in the estimate, but noise slows mixing:
    the standard deviation of the log-likelihood estimate (log_likelihood_sd) should be below ~1.5.
    The noise has two sources: the Thompson samples from which P_IO(a_t | z_t) is estimated (reduced by n_thompson), which matter most on trials
    where the participant chose an action the ideal observer finds unlikely (e.g. exploration), and the ideal observer's own trajectory z
    (reduced by N). Both need to be large enough: increasing n_thompson does little while N is small.

    Parameters are sampled on an unconstrained scale (log or logit), with Normal priors on that scale.
    The random walk proposal is adapted during burn-in (shape to the covariance of the burn-in samples, scale to an acceptance rate of ~0.15),
    and fixed afterwards.

    During burn-in only, the estimate for the current θ is also redrawn every so often. Otherwise a chain that holds an estimate that happens to be high
    (most likely where the noise is large, e.g. at a low lapse rate) rejects nearly all proposals, which shrinks the proposal scale, which traps it near its starting point.
    Burn-in samples are discarded, so this does not change the distribution that the chain targets afterwards. See stuck_chains for detecting trapped chains.

Model comparison
    Models are compared by their marginal likelihood p(a_{1:T} | o, r, M) = ∫ p(a_{1:T} | o, r, θ, M) p(θ | M) dθ, which penalises flexibility by averaging over the prior.
    It is estimated by importance sampling with a proposal fitted to the posterior samples (log_evidence). As the likelihood estimates are unbiased, so is this estimate.
    The log-likelihoods stored in a chain are not suitable: pseudo-marginal chains stay longer on estimates that happen to be high, which biases them upwards.
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit, logsumexp
from scipy.stats import multivariate_t, norm

import utils_sample
from subject import Subject, IdealObsParams
from experiment import ExperimentalEnv, ExperimentHistory, SubjectHistory, CombinedHistory, CPP_BACKEND_ERROR, make_subject


# Transforms of a hyperparameter to its unconstrained scale, and back
TRANSFORMS = {
    "log":   (np.log, np.exp),  # positive hyperparameters, e.g. CRP alpha
    "logit": (logit, expit),    # hyperparameters in (0, 1), e.g. jump probability gamma or the lapse rate
}

HYP_GROUPS = ("hyp_context", "hyp_obs", "hyp_rew")

# Free parameters that set the pseudo-counts of a Beta-Bernoulli reward prior, through its mean and concentration
REWARD_PRIOR_PARAMS = ("hyp_rew.mean", "hyp_rew.concentration")


@dataclass
class Dataset():
    """
    A participant's data, with one entry per trial
    """
    observations : np.ndarray # [T, d] observation shown to the participant
    actions      : np.ndarray # [T] action taken by the participant
    rewards      : np.ndarray # [T] reward received by the participant (0.0 or 1.0)

    @classmethod
    def from_history(cls, history: CombinedHistory) -> "Dataset":
        """
        Dataset of a simulated participant, e.g. for parameter recovery
        """
        exp_history = history.experiment_history
        return cls(observations=exp_history.observation, actions=exp_history.action.astype(int), rewards=exp_history.reward.astype(float))

    def __len__(self):
        return len(self.actions)


@dataclass(frozen=True)
class FreeParam():
    """
    A hyperparameter to fit, with a Normal prior on its unconstrained (transformed) scale.

    name:           "lapse", or "<group>.<key>" for the hyperparameter key of the group hyp_context, hyp_obs or hyp_rew (e.g. "hyp_context.gamma").
                    An array hyperparameter (e.g. "hyp_rew.alpha0" of ConjugateBernoulli) is set to the same value in all entries, which ties them.
                    Or, together, "hyp_rew.mean" and "hyp_rew.concentration" for the mean μ and concentration κ of a Beta-Bernoulli reward prior, instead of
                    its pseudo-counts: alpha0 = μκ and beta0 = (1 - μ)κ. κ sets how far a single outcome moves the agent's estimates, a fraction 1 / (κ + 1) of the way.
    transform:     "log" for positive hyperparameters, "logit" for hyperparameters in (0, 1)
    prior_loc:      mean of the Normal prior, on the unconstrained scale
    prior_scale:    standard deviation of the Normal prior, on the unconstrained scale
    """
    name        : str
    transform   : str
    prior_loc   : float = 0.0
    prior_scale : float = 1.5


class FitModel():
    """
    The ideal observer with some of its hyperparameters free.
    Maps an unconstrained parameter vector θ (one entry per free hyperparameter, in order) to the hyperparameters of the ideal observer and the lapse rate.
    """
    def __init__(self, base_params: IdealObsParams, free_params: list[FreeParam], lapse: float = 0.01, n_actions: int = 4):
        """
        :param IdealObsParams base_params: parameters of the ideal observer, whose free hyperparameters are overridden by θ
        :param list[FreeParam] free_params: hyperparameters to fit, in the order of θ
        :param float lapse: lapse rate, if it is not a free parameter
        :param int n_actions: number of actions available to the participant
        """
        for param in free_params:
            assert param.transform in TRANSFORMS, f"transform of {param.name} must be one of {list(TRANSFORMS)}"
            if param.name != "lapse" and param.name not in REWARD_PRIOR_PARAMS:
                group, _, key = param.name.partition(".")
                assert group in HYP_GROUPS, f"{param.name} must be 'lapse' or of the form '<group>.<key>', with group one of {HYP_GROUPS}"
                assert key in base_params[group], f"{key} is not a hyperparameter in {group} of base_params"
        names = {param.name for param in free_params}
        assert len(names) == len(free_params), "free parameters must be unique"
        assert 0.0 <= lapse < 1.0, "lapse must be in [0, 1)"

        if names.intersection(REWARD_PRIOR_PARAMS):
            assert names.issuperset(REWARD_PRIOR_PARAMS), f"{REWARD_PRIOR_PARAMS} must be free together"
            assert not names.intersection(("hyp_rew.alpha0", "hyp_rew.beta0")), "the reward prior is set either by its mean and concentration, or by its pseudo-counts"
            assert "alpha0" in base_params["hyp_rew"] and "beta0" in base_params["hyp_rew"], "the mean and concentration need a reward model with pseudo-counts alpha0 and beta0"

        self.base_params = base_params
        self.free_params = list(free_params)
        self.lapse = lapse
        self.n_actions = n_actions

        self.prior_loc   = np.array([param.prior_loc for param in self.free_params])
        self.prior_scale = np.array([param.prior_scale for param in self.free_params])

    @property
    def names(self) -> list[str]:
        return [param.name for param in self.free_params]

    @property
    def d(self) -> int:
        """
        Number of free parameters
        """
        return len(self.free_params)

    def to_natural(self, theta: np.ndarray) -> np.ndarray:
        """
        Free hyperparameters on their natural scale, from θ on the unconstrained scale
        """
        return np.array([TRANSFORMS[param.transform][1](x) for param, x in zip(self.free_params, theta)])

    def to_unconstrained(self, values: dict[str, float]) -> np.ndarray:
        """
        θ on the unconstrained scale, from the free hyperparameters on their natural scale, given as {name: value}
        """
        return np.array([TRANSFORMS[param.transform][0](values[param.name]) for param in self.free_params])

    def agent_params(self, theta: np.ndarray) -> tuple[IdealObsParams, float]:
        """
        Parameters of the ideal observer and lapse rate at θ
        """
        params = {**self.base_params, **{group: dict(self.base_params[group]) for group in HYP_GROUPS}} # copies, so base_params is not modified
        lapse = self.lapse
        reward_prior = {}

        for param, value in zip(self.free_params, self.to_natural(theta)):
            if param.name == "lapse":
                lapse = float(value)
                continue
            if param.name in REWARD_PRIOR_PARAMS:
                reward_prior[param.name] = float(value)
                continue
            group, _, key = param.name.partition(".")
            base = self.base_params[group][key]
            # The models expect numpy arrays for array hyperparameters, and Python floats for the others
            params[group][key] = np.full_like(base, value, dtype=float) if isinstance(base, np.ndarray) else float(value)

        if reward_prior:
            mean, concentration = reward_prior["hyp_rew.mean"], reward_prior["hyp_rew.concentration"]
            params["hyp_rew"]["alpha0"] = np.full_like(self.base_params["hyp_rew"]["alpha0"], mean * concentration, dtype=float)
            params["hyp_rew"]["beta0"] = np.full_like(self.base_params["hyp_rew"]["beta0"], (1.0 - mean) * concentration, dtype=float)

        return params, lapse

    def log_prior(self, theta: np.ndarray) -> float:
        """
        Log density of the Normal prior at θ, on the unconstrained scale (up to a constant)
        """
        z = (np.asarray(theta) - self.prior_loc) / self.prior_scale
        return float(-0.5 * np.sum(z**2))

    def sample_prior(self, n: int, seed: int | None = None) -> np.ndarray:
        """
        n draws of θ from the prior, e.g. as dispersed starting points of chains [n, d]
        """
        rng = np.random.default_rng(seed)
        return self.prior_loc + self.prior_scale * rng.standard_normal((n, self.d))


# ----------------------------------------
#   Simulated participants
# ----------------------------------------

class LapsingSubject(Subject):
    """
    A subject that, with probability lapse, takes a uniformly random action instead of the action selected by the wrapped subject,
    so that it is a participant of the kind assumed by the likelihood
    """
    def __init__(self, subject: Subject, lapse: float, n_actions: int = 4):
        self.subject = subject
        self.lapse = lapse
        self.n_actions = n_actions

    def before_action(self, o_t: np.ndarray):
        self.subject.before_action(o_t)

    def select_action(self) -> int:
        # The wrapped subject always selects an action, so that its random stream does not depend on the lapses
        a_t = self.subject.select_action()
        if utils_sample.rng.random() < self.lapse:
            return int(utils_sample.rng.integers(self.n_actions))
        return a_t

    def after_action(self, o_t: np.ndarray, a_t: int, r_t: float):
        self.subject.after_action(o_t, a_t, r_t)

    @property
    def p_action(self) -> np.ndarray:
        return (1.0 - self.lapse) * np.asarray(self.subject.p_action) + self.lapse / self.n_actions


def simulate_history(
    model: "FitModel",
    theta: np.ndarray,
    env: ExperimentalEnv,
    schedule: list[tuple[int, int, int]],
    N: int,
    seed: int | None = None,
    backend: str = "cpp"
    ) -> CombinedHistory:
    """
    History of a session simulated from the model at θ, including lapses. Its action probabilities also include the lapses.

    :param list schedule: blocks of trials, run in order, each of the form (n_trials, c_o, c_r), see experiment.run_replicate
    :param int N: number of particles of the simulated participant's ideal observer
    :param int seed: seed for the random number generators of the environment and of the participant. If None, they are seeded from fresh OS entropy.
    """
    # Independent random streams for the environment and the participant, as in experiment.run_replicate
    env_seed, observer_seed = np.random.SeedSequence(seed).spawn(2)
    env.seed(env_seed)
    utils_sample.seed(observer_seed)

    agent_params, lapse = model.agent_params(theta)
    subject = LapsingSubject(make_subject(agent_params, N, backend), lapse, model.n_actions)

    exp_history = ExperimentHistory()
    sub_history = SubjectHistory()
    for n_trials, c_o, c_r in schedule:
        env.repeat_trials(subject, experiment_history=exp_history, subject_history=sub_history, N=n_trials, c_o=c_o, c_r=c_r)

    return CombinedHistory(experiment_history=exp_history, subject_history=sub_history)


def simulate(
    model: "FitModel",
    theta: np.ndarray,
    env: ExperimentalEnv,
    schedule: list[tuple[int, int, int]],
    N: int,
    seed: int | None = None,
    backend: str = "cpp"
    ) -> Dataset:
    """
    Dataset of a participant simulated from the model at θ, including lapses, e.g. for parameter recovery. See simulate_history.
    """
    return Dataset.from_history(simulate_history(model, theta, env, schedule, N, seed, backend))


def simulate_histories(
    model: "FitModel",
    thetas: np.ndarray,
    env: ExperimentalEnv,
    schedule: list[tuple[int, int, int]],
    N: int,
    n_workers: int,
    seed: int | None = None,
    backend: str = "cpp"
    ) -> list[CombinedHistory]:
    """
    Simulate one session per θ in parallel, with one session per worker process at a time, e.g. to compare the behaviour of agents across hyperparameters.

    :param np.ndarray thetas: θ of each session [n_sessions, d], on the unconstrained scale
    :param int n_workers: number of worker processes
    :param int seed: if given, session i is seeded with seed + i (reproducible), otherwise each session is randomly seeded
    :return list[CombinedHistory]: histories in the order of thetas
    """
    assert 1 <= n_workers <= mp.cpu_count(), "Number of workers is limited to the number of hardware threads"
    if backend == "cpp" and CPP_BACKEND_ERROR is not None: # fail before starting the workers
        raise RuntimeError(CPP_BACKEND_ERROR)

    seeds = [None if seed is None else seed + i for i in range(len(thetas))]

    # 'spawn' rather than 'fork', as forking a multithreaded process (e.g. a notebook kernel) can deadlock
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(simulate_history, model, theta, env, schedule, N, s, backend) for theta, s in zip(thetas, seeds)]
        return [f.result() for f in futures]


# ----------------------------------------
#   Likelihood
# ----------------------------------------

def run_log_likelihood(
    agent_params: IdealObsParams,
    lapse: float,
    data: Dataset,
    N: int,
    n_thompson: int = 10,
    n_actions: int = 4,
    backend: str = "cpp"
    ) -> float:
    """
    Log of the product of the participant's choice probabilities along one run of the ideal observer,
    in which the ideal observer processes the participant's observations, actions and rewards (rather than acting itself).

    :param int n_thompson: number of Thompson samples per particle from which the ideal observer's action probabilities are estimated
    """
    subject = make_subject(agent_params, N, backend)

    with np.errstate(divide='ignore'): # with lapse 0, the lapse term has log probability -inf
        log_keep, log_lapse = np.log1p(-lapse), np.log(lapse / n_actions)

    ll = 0.0
    for o_t, a_t, r_t in zip(data.observations, data.actions, data.rewards):
        subject.before_action(o_t)

        # p(a_t) = (1 - ε) P_IO(a_t) + ε / n_actions
        ll += np.logaddexp(log_keep + subject.action_log_probs(n_thompson)[a_t], log_lapse)

        subject.after_action(o_t, int(a_t), float(r_t))

    return float(ll)


def log_likelihood(model: FitModel, theta: np.ndarray, data: Dataset, N: int, n_thompson: int = 10, n_runs: int = 1, backend: str = "cpp") -> float:
    """
    Estimate of log p(a_{1:T} | o_{1:T}, r_{1:T}, θ): the log of the mean likelihood across n_runs independent runs of the ideal observer.
    (The likelihood estimate is unbiased, its log is not, which is what pseudo-marginal MH needs.)
    """
    agent_params, lapse = model.agent_params(theta)
    run_lls = [run_log_likelihood(agent_params, lapse, data, N, n_thompson, model.n_actions, backend) for _ in range(n_runs)]
    return float(logsumexp(run_lls) - np.log(n_runs))


def log_likelihood_sd(
    model: FitModel,
    theta: np.ndarray,
    data: Dataset,
    N: int,
    n_thompson: int = 10,
    n_runs: int = 1,
    n_repeats: int = 20,
    backend: str = "cpp"
    ) -> float:
    """
    Standard deviation of the log-likelihood estimate at θ, across n_repeats estimates.
    Metropolis-Hastings mixes well if it is below ~1.5 near the posterior mode, otherwise increase N or n_thompson.
    The estimates have heavy tails at small N, so use enough repeats (30 or more) before trusting the standard deviation.
    """
    return float(np.std([log_likelihood(model, theta, data, N, n_thompson, n_runs, backend) for _ in range(n_repeats)]))


# ----------------------------------------
#   Metropolis-Hastings
# ----------------------------------------

@dataclass
class Chain():
    """
    Samples of a Metropolis-Hastings chain, after burn-in
    """
    names        : list[str]
    theta        : np.ndarray # [n_iter, d] samples on the unconstrained scale
    natural      : np.ndarray # [n_iter, d] samples on the natural scale
    log_lik      : np.ndarray # [n_iter] log-likelihood estimate of each sample
    accept_rate  : float      # acceptance rate after burn-in
    proposal_cov : np.ndarray # [d, d] covariance of the random walk proposal, as adapted during burn-in

    @property
    def samples(self) -> dict[str, np.ndarray]:
        """
        Samples of each free hyperparameter on its natural scale, as {name: [n_iter]}
        """
        return {name: self.natural[:, i] for i, name in enumerate(self.names)}


def run_chain(
    model: FitModel,
    data: Dataset,
    theta0: np.ndarray,
    n_iter: int,
    n_burnin: int,
    N: int,
    n_thompson: int = 10,
    n_runs: int = 1,
    backend: str = "cpp",
    seed: int | None = None,
    init_step: float = 0.1,
    target_accept: float = 0.15,
    adapt_every: int = 100,
    refresh_every: int = 25,
    print_every: int = 0,
    ) -> Chain:
    """
    Run a pseudo-marginal Metropolis-Hastings chain over θ, see the module docstring.

    :param np.ndarray theta0: initial θ, on the unconstrained scale (see FitModel.to_unconstrained and FitModel.sample_prior)
    :param int n_iter: number of iterations after burn-in, which are returned
    :param int n_burnin: number of burn-in iterations, during which the proposal is adapted
    :param int N: number of particles of the ideal observer
    :param int n_thompson: number of Thompson samples per particle from which the ideal observer's action probabilities are estimated
    :param int n_runs: number of runs of the ideal observer averaged in each likelihood estimate
    :param int seed: seed for the proposals and for the ideal observer (utils_sample.rng). If None, they are seeded from fresh OS entropy.
    :param float init_step: standard deviation of the initial proposal, in each dimension of θ
    :param float target_accept: acceptance rate the proposal scale is adapted to (optimal values are ~0.1-0.2 for noisy likelihoods)
    :param int adapt_every: number of iterations between updates of the proposal shape during burn-in. The shape is not updated in the last adapt_every iterations, which leave the scale to adapt to the final shape.
    :param int refresh_every: number of iterations between redraws of the likelihood estimate of the current θ during burn-in, see the module docstring
    :param int print_every: if > 0, print progress every print_every iterations
    """
    # Independent random streams for the proposals and the ideal observer
    # (always reseeded, as copies of utils_sample.rng in worker processes would otherwise all draw the same random numbers)
    mh_seed, observer_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(mh_seed)
    utils_sample.seed(observer_seed)

    d = model.d
    theta = np.asarray(theta0, dtype=float)
    lp = model.log_prior(theta)
    ll = log_likelihood(model, theta, data, N, n_thompson, n_runs, backend)

    # Proposal covariance is scale^2 * shape
    shape = np.eye(d)
    log_scale = np.log(init_step)

    n_total = n_burnin + n_iter
    thetas = np.empty((n_total, d))
    log_liks = np.empty(n_total)
    accepted = np.zeros(n_total, dtype=bool)

    for it in range(n_total):
        # During burn-in only, so that a chain cannot be trapped by an estimate that happens to be high
        if 0 < it < n_burnin and it % refresh_every == 0:
            ll = log_likelihood(model, theta, data, N, n_thompson, n_runs, backend)

        prop = rng.multivariate_normal(theta, np.exp(2 * log_scale) * shape)
        lp_prop = model.log_prior(prop)
        ll_prop = log_likelihood(model, prop, data, N, n_thompson, n_runs, backend)

        # Pseudo-marginal acceptance: after burn-in, ll of the current θ is the stored estimate, never recomputed
        log_ratio = (ll_prop + lp_prop) - (ll + lp)
        if np.log(rng.random()) < log_ratio:
            theta, lp, ll = prop, lp_prop, ll_prop
            accepted[it] = True

        thetas[it] = theta
        log_liks[it] = ll

        # Adapt the proposal during burn-in only
        if it < n_burnin:
            # Scale: Robbins-Monro towards the target acceptance rate
            accept_prob = np.exp(min(0.0, log_ratio)) if np.isfinite(log_ratio) else 0.0
            log_scale += (accept_prob - target_accept) / (it + 1) ** 0.6

            # Shape: covariance of the second half of burn-in so far, once it has enough distinct samples,
            # with the scale reset to the optimal scaling 2.38 / sqrt(d) of a Gaussian target (Roberts & Rosenthal 2001).
            # Not in the last adapt_every iterations, so that the scale keeps what it learns about the final shape.
            window = slice((it + 1) // 2, it + 1)
            if (it + 1) % adapt_every == 0 and it + 1 <= n_burnin - adapt_every and accepted[window].sum() > 2 * d:
                shape = np.atleast_2d(np.cov(thetas[window].T)) + 1e-8 * np.eye(d)
                log_scale = np.log(2.38 / np.sqrt(d))

        if print_every > 0 and (it + 1) % print_every == 0:
            phase = "burn-in" if it < n_burnin else "sampling"
            recent = accepted[max(0, it + 1 - print_every): it + 1].mean()
            print(f"[{phase}] iteration {it + 1}/{n_total}, log-lik {ll:.2f}, acceptance (last {print_every}) {recent:.2f}, θ {np.round(model.to_natural(theta), 3)}")

    kept = slice(n_burnin, n_total)
    return Chain(
        names=model.names,
        theta=thetas[kept],
        natural=np.array([model.to_natural(t) for t in thetas[kept]]).reshape(n_iter, d),
        log_lik=log_liks[kept],
        accept_rate=float(accepted[kept].mean()) if n_iter > 0 else float("nan"),
        proposal_cov=np.exp(2 * log_scale) * shape,
    )


def run_chains(
    model: FitModel,
    data: Dataset,
    theta0s: np.ndarray,
    n_iter: int,
    n_burnin: int,
    N: int,
    n_workers: int,
    n_thompson: int = 10,
    n_runs: int = 1,
    backend: str = "cpp",
    seed: int | None = None,
    **chain_kwargs
    ) -> list[Chain]:
    """
    Run independent chains in parallel, with one chain per worker process at a time.

    :param np.ndarray theta0s: initial θ of each chain [n_chains, d], on the unconstrained scale
    :param int n_workers: number of worker processes
    :param int seed: if given, chain i is seeded with seed + i (reproducible), otherwise each chain is randomly seeded
    :param chain_kwargs: further arguments of run_chain (e.g. target_accept)
    :return list[Chain]: chains in the order of theta0s
    """
    assert 1 <= n_workers <= mp.cpu_count(), "Number of workers is limited to the number of hardware threads"
    if backend == "cpp" and CPP_BACKEND_ERROR is not None: # fail before starting the workers
        raise RuntimeError(CPP_BACKEND_ERROR)

    seeds = [None if seed is None else seed + i for i in range(len(theta0s))]

    # 'spawn' rather than 'fork', as forking a multithreaded process (e.g. a notebook kernel) can deadlock
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [
            pool.submit(run_chain, model, data, theta0, n_iter, n_burnin, N, n_thompson=n_thompson, n_runs=n_runs, backend=backend, seed=s, **chain_kwargs)
            for theta0, s in zip(theta0s, seeds)
            ]
        return [f.result() for f in futures]


def stuck_chains(chains: list[Chain], min_accept: float = 0.05, min_relative_step: float = 0.1) -> list[int]:
    """
    Indices of chains that are likely trapped, which barely move and so inflate R-hat and deflate ESS by themselves.

    :param float min_accept: chains with a lower acceptance rate after burn-in are flagged
    :param float min_relative_step: chains whose proposal standard deviation is smaller than this fraction of the median across chains are flagged
    """
    steps = np.array([np.sqrt(np.diag(chain.proposal_cov)).mean() for chain in chains])
    return [i for i, chain in enumerate(chains) if chain.accept_rate < min_accept or steps[i] < min_relative_step * np.median(steps)]


def split_chains(chains: list[Chain]) -> np.ndarray:
    """
    Samples on the unconstrained scale, with each chain split into its first and second half [2 * n_chains, n, d],
    so that diagnostics also detect chains that drift within themselves
    """
    n = min(len(chain.theta) for chain in chains) // 2
    return np.stack([half for chain in chains for half in (chain.theta[:n], chain.theta[n:2 * n])])


def rhat(chains: list[Chain]) -> dict[str, float]:
    """
    Split R-hat (Gelman et al. 2013) of each free hyperparameter across chains, on the unconstrained scale.
    Values below ~1.01 indicate that the chains have converged to the same distribution.
    """
    halves = split_chains(chains)
    n = halves.shape[1]

    within = halves.var(axis=1, ddof=1).mean(axis=0)
    between = n * halves.mean(axis=1).var(axis=0, ddof=1)
    var_plus = (n - 1) / n * within + between / n

    return {name: float(r) for name, r in zip(chains[0].names, np.sqrt(var_plus / within))}


def ess(chains: list[Chain]) -> dict[str, float]:
    """
    Effective sample size of each free hyperparameter across chains, on the unconstrained scale (Gelman et al. 2013, ch. 11.5):
    the number of independent samples that would estimate the posterior mean as precisely as the (autocorrelated) samples of the chains.
    A few hundred are enough for medians and 95% intervals, ~1000 or more give smooth histograms.
    """
    halves = split_chains(chains)
    m, n, _ = halves.shape

    # Autocovariance of each split chain at lags 0 ... n-1, by FFT [m, n, d]
    centred = halves - halves.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centred, n=2 * n, axis=1)
    acov = np.fft.irfft(spectrum * np.conj(spectrum), n=2 * n, axis=1)[:, :n] / n

    within = acov[:, 0].mean(axis=0) * n / (n - 1)
    var_plus = (n - 1) / n * within + halves.mean(axis=1).var(axis=0, ddof=1)

    # Autocorrelation at each lag, combining the chains [n, d]
    rho = 1.0 - (within - acov.mean(axis=0)) / var_plus

    result = {}
    for j, name in enumerate(chains[0].names):
        # Geyer's initial monotone sequence: sums of pairs of consecutive autocorrelations, up to the first non-positive pair, made non-increasing
        pairs = rho[: 2 * (n // 2), j].reshape(-1, 2).sum(axis=1)
        non_positive = np.flatnonzero(pairs <= 0.0)
        pairs = np.minimum.accumulate(pairs[: non_positive[0] if len(non_positive) else len(pairs)])
        tau = -1.0 + 2.0 * pairs.sum() # integrated autocorrelation time

        # Lower bound on tau as in Stan, so that the estimate stays finite for (unusual) anticorrelated chains
        result[name] = float(m * n / max(tau, 1.0 / np.log10(m * n)))

    return result


# ----------------------------------------
#   Model comparison
# ----------------------------------------

@dataclass
class Evidence():
    """
    Estimate of the log marginal likelihood of a participant's choices under a model
    """
    log_z : float # estimate of log p(a_{1:T} | o, r, M)
    se    : float # standard error of the estimate (delta method), itself unreliable if ess is small
    ess   : float # effective sample size of the importance weights, out of the number of samples


def log_likelihoods(model: FitModel, thetas: np.ndarray, data: Dataset, N: int, n_thompson: int, n_runs: int, backend: str, seed) -> np.ndarray:
    """
    Log-likelihood estimate at each θ [len(thetas)]. Always reseeded, as run_chain, because it runs in worker processes.
    """
    utils_sample.seed(seed)
    return np.array([log_likelihood(model, theta, data, N, n_thompson, n_runs, backend) for theta in thetas])


def log_evidence(
    model: FitModel,
    chains: list[Chain],
    data: Dataset,
    N: int,
    n_workers: int,
    n_thompson: int = 10,
    n_runs: int = 1,
    n_samples: int = 2000,
    df: float = 5.0,
    backend: str = "cpp",
    seed: int | None = None,
    ) -> Evidence:
    """
    Estimate the log marginal likelihood of the data under the model, by importance sampling on the unconstrained scale, see the module docstring.
    The proposal is a multivariate Student-t with the mean and covariance of the posterior samples as its location and shape.
    Its tails are heavier than those of the Normal prior, and it is wider than the posterior, which keeps the importance weights bounded.

    :param list[Chain] chains: chains of the model fitted to the same data
    :param int n_samples: number of importance samples. The effective sample size of the result should be a sizeable fraction of it.
    :param float df: degrees of freedom of the proposal
    :param int seed: seed for the importance samples and the ideal observers. If None, they are seeded from fresh OS entropy.
    """
    assert 1 <= n_workers <= mp.cpu_count(), "Number of workers is limited to the number of hardware threads"
    if backend == "cpp" and CPP_BACKEND_ERROR is not None: # fail before starting the workers
        raise RuntimeError(CPP_BACKEND_ERROR)

    proposal_seed, *worker_seeds = np.random.SeedSequence(seed).spawn(n_workers + 1)

    samples = np.concatenate([chain.theta for chain in chains])
    proposal = multivariate_t(loc=samples.mean(axis=0), shape=np.atleast_2d(np.cov(samples.T)), df=df, seed=np.random.default_rng(proposal_seed))
    thetas = proposal.rvs(n_samples).reshape(n_samples, model.d)

    # 'spawn' rather than 'fork', as forking a multithreaded process (e.g. a notebook kernel) can deadlock
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [
            pool.submit(log_likelihoods, model, batch, data, N, n_thompson, n_runs, backend, s)
            for batch, s in zip(np.array_split(thetas, n_workers), worker_seeds)
            ]
        ll = np.concatenate([f.result() for f in futures])

    # The normalised prior, unlike FitModel.log_prior, as its constant is part of the marginal likelihood
    log_weights = ll + norm.logpdf(thetas, model.prior_loc, model.prior_scale).sum(axis=1) - proposal.logpdf(thetas)
    weights = np.exp(log_weights - log_weights.max())

    return Evidence(
        log_z=float(logsumexp(log_weights) - np.log(n_samples)),
        se=float(weights.std(ddof=1) / weights.mean() / np.sqrt(n_samples)),
        ess=float(weights.sum() ** 2 / np.sum(weights**2)),
    )


# ----------------------------------------
#   Predictions
# ----------------------------------------

def run_action_log_probs(
    agent_params: IdealObsParams,
    lapse: float,
    data: Dataset,
    N: int,
    n_thompson: int = 10,
    n_actions: int = 4,
    backend: str = "cpp"
    ) -> np.ndarray:
    """
    Log probability of each action on each trial, including lapses [T, n_actions], along one run of the ideal observer that processes the participant's
    observations, actions and rewards. As run_log_likelihood, which only keeps the probabilities of the participant's choices.
    """
    subject = make_subject(agent_params, N, backend)

    with np.errstate(divide='ignore'): # with lapse 0, the lapse term has log probability -inf
        log_keep, log_lapse = np.log1p(-lapse), np.log(lapse / n_actions)

    log_probs = np.zeros((len(data), n_actions))
    for t, (o_t, a_t, r_t) in enumerate(zip(data.observations, data.actions, data.rewards)):
        subject.before_action(o_t)

        # p(a) = (1 - ε) P_IO(a) + ε / n_actions
        log_probs[t] = np.logaddexp(log_keep + subject.action_log_probs(n_thompson), log_lapse)

        subject.after_action(o_t, int(a_t), float(r_t))

    return log_probs


def action_log_probs_batch(model: FitModel, thetas: np.ndarray, data: Dataset, N: int, n_thompson: int, backend: str, seed) -> np.ndarray:
    """
    Log action probabilities of one run of the ideal observer at each θ [len(thetas), T, n_actions]. Always reseeded, as run_chain, because it runs in worker processes.
    """
    utils_sample.seed(seed)
    # Filled in place, so that an empty batch (more workers than runs) still has 3 dimensions
    log_probs = np.zeros((len(thetas), len(data), model.n_actions))
    for k, theta in enumerate(thetas):
        log_probs[k] = run_action_log_probs(*model.agent_params(theta), data, N, n_thompson, model.n_actions, backend)
    return log_probs


def predicted_action_log_probs(
    model: FitModel,
    thetas: np.ndarray,
    data: Dataset,
    N: int,
    n_workers: int,
    n_thompson: int = 10,
    backend: str = "cpp",
    seed: int | None = None,
    ) -> np.ndarray:
    """
    Log action probabilities on each trial of the participant's session, from one run of the ideal observer per θ, in parallel, e.g. to predict held-out choices.

    :param np.ndarray thetas: [n_runs, d] on the unconstrained scale (repeat a θ for several runs)
    :param int n_workers: number of worker processes
    :param int seed: seed for the ideal observers. If None, they are seeded from fresh OS entropy.
    :return np.ndarray: [n_runs, T, n_actions], including lapses
    """
    assert 1 <= n_workers <= mp.cpu_count(), "Number of workers is limited to the number of hardware threads"
    if backend == "cpp" and CPP_BACKEND_ERROR is not None: # fail before starting the workers
        raise RuntimeError(CPP_BACKEND_ERROR)

    # 'spawn' rather than 'fork', as forking a multithreaded process (e.g. a notebook kernel) can deadlock
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [
            pool.submit(action_log_probs_batch, model, batch, data, N, n_thompson, backend, s)
            for batch, s in zip(np.array_split(thetas, n_workers), np.random.SeedSequence(seed).spawn(n_workers))
            ]
        return np.concatenate([f.result() for f in futures])
