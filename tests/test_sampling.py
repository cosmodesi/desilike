import logging
import warnings

import numpy as np
import pytest
from jax import numpy as jnp

import desilike
from desilike import sampling, Samples
from desilike.likelihoods import BaseGaussianLikelihood


SAMPLER_CLS = dict(
    dynesty=sampling.DynestySampler,
    emcee=sampling.EmceeSampler,
    grid=sampling.GridSampler,
    hmc=sampling.HMCSampler,
    importance=sampling.ImportanceSampler,
    mclmc=sampling.MCLMCSampler,
    mhmcmc=sampling.MetropolisHastingsSampler,
    nautilus=sampling.NautilusSampler,
    nuts=sampling.NoUTurnSampler,
    pocomc=sampling.PocoMCSampler,
    qmc=sampling.QMCSampler,
    zeus=sampling.ZeusSampler)
KWARGS_INIT = dict(
    dynesty=dict(dynamic=True, nlive=100),
    emcee=dict(n_walkers=4),
    nautilus=dict(n_networks=1, n_live=300),
    pocomc=dict(n_effective=200, n_active=100),
    zeus=dict(n_walkers=4))
KWARGS_INIT_FAST = dict(
    dynesty=dict(dynamic=True, nlive=30),
    emcee=dict(n_walkers=4),
    nautilus=dict(n_networks=1, n_live=100),
    pocomc=dict(n_effective=10, n_active=5, flow='nsf3'),
    zeus=dict(n_walkers=4))
KWARGS_RUN = dict(
    dynesty=dict(n_effective=0),
    emcee=dict(gelman_rubin=float('inf')),
    grid=dict(grid=np.linspace(0, 1, 50)),
    importance=dict(samples=Samples(
        a=np.repeat(np.linspace(0, 1, 50), 50),
        b=np.tile(np.linspace(0, 1, 50), 50),
        log_posterior=np.zeros(50**2))),
    nautilus=dict(n_eff=100),
    pocomc=dict(n_total=100, n_evidence=100),
    qmc=dict(size=10000),
    zeus=dict(gelman_rubin=float('inf')))
KWARGS_RUN_FAST = dict(
    dynesty=dict(maxiter=10),
    importance=dict(samples=Samples(
        a=np.repeat(np.linspace(0, 1, 11), 11),
        b=np.tile(np.linspace(0, 1, 11), 11),
        log_posterior=np.zeros(11**2))),
    emcee=dict(max_steps=10, gelman_rubin=float('inf')),
    grid=dict(grid=np.linspace(0, 1, 11)),
    hmc=dict(max_steps=10),
    mclmc=dict(max_steps=10),
    mhmcmc=dict(max_steps=10),
    nautilus=dict(n_eff=0, n_like_max=100),
    nuts=dict(max_steps=10),
    pocomc=dict(n_total=10, n_evidence=0),
    qmc=dict(size=100),
    zeus=dict(max_steps=10, gelman_rubin=float('inf')))


for kwargs in [KWARGS_INIT, KWARGS_INIT_FAST, KWARGS_RUN, KWARGS_RUN_FAST]:
    for sampler in SAMPLER_CLS:
        if sampler not in kwargs:
            kwargs[sampler] = dict()


@pytest.fixture
def likelihood():

    class Likelihood(BaseGaussianLikelihood):

        def calculate(self, **kwargs):
            self.flattheory = jnp.array([kwargs[name] for name in ['a', 'b']])
            self.c = kwargs['a'] + kwargs['b']
            self.d = np.arange(3) * self.c
            super().calculate()

    likelihood = Likelihood(np.array([0.4, 0.6]), covariance=np.eye(2) * 0.01)
    likelihood.init.params = dict(
        a=dict(prior=dict(dist='norm', limits=[0, 1], loc=0.4, scale=0.1)),
        b=dict(prior=dict(dist='uniform', limits=[0, 1])),
        c=dict(derived=True), d=dict(derived=True, shape=(3, )))

    return likelihood


@pytest.mark.mpi
@pytest.mark.parametrize('key', SAMPLER_CLS.keys())
def test_accuracy(likelihood, key):
    # Test that all sampling work with a simple two-dimensional likelihood and
    # produce acceptable results.

    rng = 42 if key != 'zeus' else None  # zeus does not support seeds
    sampler = SAMPLER_CLS[key](likelihood, rng=rng, **KWARGS_INIT[key])
    results = sampler.run(**KWARGS_RUN[key])

    # The mean should match.
    keys = likelihood.varied_params.names()
    assert np.allclose(results.mean(keys), likelihood.flatdata, atol=0.05,
                       rtol=0)
    # The covariance should match.
    cov = np.linalg.inv(likelihood.precision + np.array([[100, 0], [0, 0]]))
    cov_err = np.sqrt(
        (cov**2 + np.outer(np.diag(cov), np.diag(cov))) / 100)
    assert np.allclose(results.covariance(keys), cov, atol=3 * cov_err)


@pytest.mark.mpi
def test_importance_combine(likelihood):
    # Test that importance sampling can combine two likelihood without
    # double counting the prior. We use Gaussian quadrature integration to
    # speed up results.

    deg = 30
    x, weight = np.polynomial.legendre.leggauss(deg)
    x = (x + 1) / 2  # shift from [-1, +1] to [0, 1]
    weight /= 2
    log_weight = np.log(np.outer(weight, weight).flatten())

    sampler = sampling.GridSampler(likelihood)
    results = sampler.run(grid=x)
    results['log_weight'] += log_weight

    sampler = sampling.ImportanceSampler(likelihood)
    results = sampler.run(samples=results, resample=False)

    cov = np.linalg.inv(2 * likelihood.precision +
                        np.array([[100, 0], [0, 0]]))
    keys = likelihood.varied_params.names()
    assert np.allclose(results.mean(keys), likelihood.flatdata, atol=1e-6)
    assert np.allclose(results.covariance(keys), cov, atol=1e-3)


@pytest.mark.mpi_skip
@pytest.mark.parametrize('key', SAMPLER_CLS.keys())
def test_derived(likelihood, key):
    # Test that derived parameters are correctly tracked.

    sampler = SAMPLER_CLS[key](likelihood, rng=42, **KWARGS_INIT_FAST[key])
    results = sampler.run(**KWARGS_RUN_FAST[key])
    assert np.allclose(results['a'] + results['b'], results['c'])
    for i in range(3):
        assert np.allclose((results['a'] + results['b']) * i,
                           results['d'][:, i])


@pytest.mark.mpi_skip
@pytest.mark.parametrize('key', SAMPLER_CLS.keys())
def test_save(likelihood, key, tmp_path):
    # Check that the sampler correctly saves results and state, if applicable.

    sampler_1 = SAMPLER_CLS[key](
        likelihood, rng=42, directory=tmp_path, **KWARGS_INIT_FAST[key])
    results_1 = sampler_1.run(**KWARGS_RUN_FAST[key])

    # The second sampler should not create any new samples if old results
    # are read correctly.
    sampler_2 = SAMPLER_CLS[key](
        likelihood, rng=43, directory=tmp_path, **KWARGS_INIT_FAST[key])
    results_2 = sampler_2.run(**KWARGS_RUN_FAST[key])

    assert len(results_1) == len(results_2)
    statistic = ('log_posterior' if 'log_posterior' in results_1.keys else
                 'log_likelihood')
    assert np.allclose(results_1[statistic], results_2[statistic], atol=1e-6)


@pytest.mark.mpi_skip
@pytest.mark.parametrize('key', SAMPLER_CLS.keys())
def test_rng(likelihood, key):
    # Test that specifying the random seed leads to reproducible results.

    if key == 'zeus':
        pytest.skip("Zeus does not support specifying a random seed.")

    sampler_1 = SAMPLER_CLS[key](
        likelihood, rng=42, **KWARGS_INIT_FAST[key])
    results_1 = sampler_1.run(**KWARGS_RUN_FAST[key])

    sampler_2 = SAMPLER_CLS[key](
        likelihood, rng=42, **KWARGS_INIT_FAST[key])
    results_2 = sampler_2.run(**KWARGS_RUN_FAST[key])

    assert len(results_1) == len(results_2)

    statistic = ('log_posterior' if 'log_posterior' in results_1.keys else
                 'log_likelihood')
    assert np.allclose(results_1[statistic], results_2[statistic], atol=1e-6)


@pytest.mark.mpi_skip
@pytest.mark.parametrize('key', ['emcee', 'hmc', 'mhmcmc', 'zeus'])
def test_continue_chain(likelihood, key):
    # Test that we can continue a chain.

    sampler = SAMPLER_CLS[key](likelihood, rng=42, **KWARGS_INIT_FAST[key])
    chains_10 = sampler.run(
        burn_in=0, min_steps=10, max_steps=10, concatenate=False)
    sampler = SAMPLER_CLS[key](
        likelihood, rng=43, chains=[c.copy() for c in chains_10],
        **KWARGS_INIT_FAST[key])
    chains_20 = sampler.run(
        burn_in=0, min_steps=20, max_steps=20, concatenate=False)

    for chain_10, chain_20 in zip(chains_10, chains_20):
        assert len(chain_10) == 10
        assert len(chain_20) == 20
        assert np.allclose(chain_10['a'], chain_20['a'][:10])


@pytest.mark.mpi_skip
def test_metropolis_hastings_fast(likelihood):
    # Test we can pass fast parameters to the Metropolis-Hastings sampler.

    sampler = sampling.MetropolisHastingsSampler(
        likelihood, rng=42, fast=['a'], f_fast=1)
    sampler.run(max_steps=100)


@pytest.mark.mpi_skip
@pytest.mark.parametrize('key', ['nuts'])
def test_adapt(likelihood, key):
    # Check that the BlackJAXSampler can adapt.

    max_steps = 10_000
    kwargs = dict(n_chains=1, inverse_mass_matrix=np.repeat(1e-10, 2), rng=42)
    sampler = SAMPLER_CLS[key](likelihood, **kwargs)
    chain = sampler.run(max_steps=max_steps, burn_in=0, ess=100,
                        adaptation_steps=0)
    # Should not have converged because of bad mass matrix.
    assert len(chain) == max_steps

    sampler = SAMPLER_CLS[key](likelihood, **kwargs)
    chain = sampler.run(max_steps=max_steps, burn_in=0, ess=100,
                        adaptation_steps=5000)
    # Should have converged with updated mass matrix.
    assert len(chain) < max_steps / 2


@pytest.mark.mpi_skip
def test_likelihood_scalar_parameters_only():
    # A likelihood whose theory takes scalar parameters, not arrays of shape
    # (1, ), is compiled.

    class Likelihood(BaseGaussianLikelihood):

        def calculate(self, a=0.5, b=0.5):
            # Fails for arrays of shape (1, ): (2, 1) @ (2, 2).
            self.flattheory = jnp.stack([a, b]) @ jnp.eye(2)
            super().calculate()

    likelihood = Likelihood(np.array([0.4, 0.6]), covariance=np.eye(2) * 0.01)
    likelihood.init.params = dict(a=dict(prior=dict(limits=[0, 1])),
                                  b=dict(prior=dict(limits=[0, 1])))
    sampler = sampling.MetropolisHastingsSampler(likelihood, rng=42)
    assert sampler._likelihood is not sampler.likelihood  # compiled


@pytest.mark.mpi_skip
def test_likelihood_not_traceable():
    # Samplers fall back to plain calls of a likelihood JAX cannot trace.

    class Likelihood(BaseGaussianLikelihood):

        def calculate(self, a=0.5, b=0.5):
            self.flattheory = np.array([float(a), float(b)])
            super().calculate()

    likelihood = Likelihood(np.array([0.4, 0.6]), covariance=np.eye(2) * 0.01)
    likelihood.init.params = dict(a=dict(prior=dict(limits=[0, 1])),
                                  b=dict(prior=dict(limits=[0, 1])))
    sampler = sampling.MetropolisHastingsSampler(likelihood, rng=42)
    assert sampler._likelihood is sampler.likelihood  # not compiled
    sampler.run(max_steps=10, burn_in=0)


@pytest.mark.mpi_skip
def test_burn_in_fraction(likelihood):
    # A float burn-in removes that fraction of each chain.

    sampler = sampling.MetropolisHastingsSampler(likelihood, n_chains=2,
                                                 rng=42)
    chains = sampler.run(burn_in=0.5, max_steps=100, concatenate=False)
    n_steps = len(sampler.chains[0])
    assert len(chains[0]) == n_steps - int(0.5 * n_steps)


@pytest.mark.mpi_skip
def test_initialize(likelihood):
    # Exactly n_chains chains start where the posterior is finite. If there
    # is no such point, initializing fails.

    likelihood.init.params['a'].update(ref=dict(limits=[-0.2, 1.0]))
    sampler = sampling.MetropolisHastingsSampler(likelihood, n_chains=4,
                                                 rng=42)
    sampler.run(max_steps=10, burn_in=0)
    assert len(sampler.chains) == 4
    assert all(len(chain) == 10 for chain in sampler.chains)

    likelihood.init.params['a'].update(ref=dict(limits=[-2.0, -1.0]))
    sampler = sampling.MetropolisHastingsSampler(likelihood, n_chains=2,
                                                 rng=42)
    with pytest.raises(ValueError):
        sampler.run(max_steps=10, max_init_attempts=3)


@pytest.mark.mpi_skip
def test_prior_transform():
    # The prior transform only uses the varied parameters, even if a fixed
    # parameter comes first.

    class Likelihood(BaseGaussianLikelihood):

        def calculate(self, z=0.0, a=0.5, b=0.5):
            self.flattheory = jnp.array([a, b]) + z
            super().calculate()

    likelihood = Likelihood(np.array([0.4, 3.0]), covariance=np.eye(2) * 0.01)
    likelihood.init.params = dict(
        z=dict(value=0.0, fixed=True), a=dict(prior=dict(limits=[0, 1])),
        b=dict(prior=dict(limits=[2, 4])))
    sampler = sampling.NautilusSampler(
        likelihood, rng=42, **KWARGS_INIT_FAST['nautilus'])
    assert np.allclose(sampler._prior_transform(np.array([0.5, 0.5])),
                       [0.5, 3.0])


@pytest.mark.parametrize('key', ['dynesty', 'nautilus', 'pocomc'])
def test_log_posterior(likelihood, key):
    # Population samplers return the log-posterior and log-prior of their
    # samples, which importance sampling needs, also with MPI.

    sampler = SAMPLER_CLS[key](likelihood, rng=42, **KWARGS_INIT_FAST[key])
    results = sampler.run(**KWARGS_RUN_FAST[key])
    for i in range(5):
        params = dict(a=results['a'][i], b=results['b'][i])
        assert np.isclose(results['log_posterior'][i], likelihood(params))
        assert np.isclose(results['log_prior'][i],
                          likelihood.all_params.prior(**params))
    sampling.ImportanceSampler(likelihood).run(results)
    if key != 'pocomc':  # nested samplers give the evidence
        assert np.isfinite(results.meta['log_evidence'])


@pytest.mark.mpi_skip
@pytest.mark.parametrize('engine', ['sobol', 'halton', 'lhs'])
def test_qmc_rng(likelihood, engine):
    # The scipy QMC engines use the random number generator of the sampler.

    results_1 = sampling.QMCSampler(likelihood, rng=42).run(
        engine=engine, size=16)
    results_2 = sampling.QMCSampler(likelihood, rng=42).run(
        engine=engine, size=16)
    assert np.allclose(results_1['a'], results_2['a'])


@pytest.mark.mpi_skip
def test_static_load(likelihood, tmp_path):
    # Static samplers reuse samples read from disk, but not earlier runs.

    sampler_1 = sampling.GridSampler(likelihood, directory=tmp_path)
    results_1 = sampler_1.run(grid=5)

    sampler_2 = sampling.GridSampler(likelihood, directory=tmp_path)
    sampler_2.get_samples = None  # Must not be called.
    results_2 = sampler_2.run(grid=5)
    assert np.allclose(results_1['log_posterior'], results_2['log_posterior'])

    assert len(sampler_1.run(grid=3)) == 3**2


@pytest.mark.mpi_skip
def test_gelman_rubin_none(likelihood):
    # Ensemble samplers do not warn about the Gelman-Rubin statistic if it is
    # not used.

    sampler = sampling.EmceeSampler(likelihood, rng=42, n_walkers=4)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='Gelman-Rubin')
        sampler.run(gelman_rubin=None, min_steps=300, max_steps=300)


@pytest.mark.mpi_skip
def test_metropolis_hastings_drag(likelihood):
    # With dragging, derived parameters belong to the chain positions.

    sampler = sampling.MetropolisHastingsSampler(
        likelihood, rng=42, fast=['b'], f_drag=3)
    results = sampler.run(max_steps=200, burn_in=0)
    assert np.allclose(results['a'] + results['b'], results['c'])


@pytest.mark.parametrize('key', ['emcee', 'pocomc', 'zeus'])
@pytest.mark.parametrize('n_derived', [0, 1])
def test_few_derived(key, n_derived):
    # Samplers work with no derived parameter and with a single one, also
    # with MPI.

    class Likelihood(BaseGaussianLikelihood):

        def calculate(self, a=0.5, b=0.5):
            self.flattheory = jnp.array([a, b])
            self.c = a + b
            super().calculate()

    likelihood = Likelihood(np.array([0.4, 0.6]), covariance=np.eye(2) * 0.01)
    likelihood.init.params = dict(a=dict(prior=dict(limits=[0, 1])),
                                  b=dict(prior=dict(limits=[0, 1])))
    if n_derived:
        likelihood.init.params['c'] = dict(derived=True)
    sampler = SAMPLER_CLS[key](likelihood, rng=42, **KWARGS_INIT_FAST[key])
    results = sampler.run(**KWARGS_RUN_FAST[key])
    assert ('c' in results.keys) == bool(n_derived)


@pytest.mark.mpi_skip
def test_emcee_chains(likelihood):
    # emcee continues given chains, whatever their number.

    chains = sampling.MetropolisHastingsSampler(
        likelihood, n_chains=4, rng=42).run(max_steps=10, concatenate=False)
    sampler = sampling.EmceeSampler(likelihood, chains=chains, rng=42)
    sampler.run(max_steps=20, gelman_rubin=float('inf'))
    assert len(sampler.chains) == 4


@pytest.mark.mpi_skip
@pytest.mark.parametrize('key', ['hmc', 'nuts'])
def test_adapt_default(likelihood, key):
    # HMC and NUTS adapt their step size by default.

    sampler = SAMPLER_CLS[key](likelihood, rng=42)
    sampler.run(max_steps=10, burn_in=0)
    assert sampler.kernel_args['step_size'] != 1e-3


@pytest.mark.mpi_skip
def test_adapt_mclmc(likelihood):
    # MCLMC tunes L, the step size and the mass matrix.

    sampler = sampling.MCLMCSampler(likelihood, rng=42)
    sampler.run(max_steps=10, burn_in=0, adaptation_steps=200)
    assert sampler.kernel_args['L'] != 1.
    assert sampler.kernel_args['step_size'] != 0.1
    assert np.shape(sampler.kernel_args['inverse_mass_matrix']) == (2, )


@pytest.mark.mpi_skip
def test_resume(likelihood, tmp_path):
    # A resumed run uses the new convergence criteria and starts from the
    # adapted proposal of Metropolis-Hastings.

    sampler = sampling.MetropolisHastingsSampler(
        likelihood, n_chains=2, rng=42, directory=tmp_path)
    sampler.run(gelman_rubin=10, max_steps=600)
    assert len(sampler.chains[0]) == 600

    sampler = sampling.MetropolisHastingsSampler(
        likelihood, n_chains=2, rng=43, directory=tmp_path)
    sampler.run(gelman_rubin=10, ess=1e6, max_steps=700)
    assert len(sampler.chains[0]) == 700
    acceptance = np.mean([np.mean(np.diff(chain['a'][600:]) != 0)
                          for chain in sampler.chains])
    assert acceptance > 0.22  # 0.10 to 0.17 without the adapted proposal


@pytest.mark.mpi_skip
def test_burn_in_long(likelihood):
    # A burn-in longer than the chains at the first check does not fail.

    sampler = sampling.MetropolisHastingsSampler(likelihood, rng=42)
    sampler.run(burn_in=300, max_steps=600)


@pytest.mark.mpi_skip
def test_fast_unchanged(likelihood):
    # The list of fast parameters given by the user is not modified.

    fast = ['b']
    sampling.MetropolisHastingsSampler(likelihood, fast=fast)
    sampling.MetropolisHastingsSampler(likelihood, fast=fast)
    assert fast == ['b']


@pytest.mark.mpi_skip
def test_zeus_logging(likelihood):
    # zeus keeps the logging level set by the user.

    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    try:
        desilike.setup_logging('error')
        sampling.ZeusSampler(likelihood, **KWARGS_INIT_FAST['zeus'])
        assert root.level == logging.ERROR
    finally:
        root.handlers = handlers
        root.setLevel(level)


@pytest.mark.mpi_skip
def test_latex(likelihood):
    # Samples from samplers carry the latex labels of the parameters.

    likelihood.init.params['a'].update(latex=r'\alpha')
    results = sampling.GridSampler(likelihood).run(grid=3)
    assert results.latex['a'] == r'$\alpha$'


@pytest.mark.mpi_skip
def test_rng_integer(likelihood):
    # NumPy integers are accepted as seeds.

    sampling.MetropolisHastingsSampler(likelihood, rng=np.int64(42)).run(
        max_steps=10)
