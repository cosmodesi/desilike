import arviz
import emcee
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from desilike import statistics


@pytest.mark.mpi_skip
def test_samples_basic():
    # Test the basic functionality of Samples.

    samples = statistics.Samples(
        a=np.linspace(0, 1, 10), b=range(10), c=np.arange(30).reshape(10, 3))
    samples['d'] = np.arange(20).reshape(10, 2)

    with pytest.raises(ValueError):
        samples['e'] = np.arange(5)  # wrong length

    assert set(samples.keys) == {'a', 'b', 'c', 'd'}
    assert len(samples[:5]) == 5
    samples.append(samples[:5])
    assert len(samples) == 15

    for key in samples.keys:
        assert isinstance(samples[key], np.ndarray)
        assert len(samples[key]) == 15

    assert isinstance(samples[0], dict)

    with pytest.raises(ValueError):
        samples.append(statistics.Samples(a=[1, 2]))  # not all keys present

    np.random.seed(42)
    mean = [0, 1]
    cov = [[1, 0.5], [0.5, 2.0]]
    n = 10000
    x = np.random.multivariate_normal(mean, cov, size=10000)
    samples = statistics.Samples(a=x[:, 0], b=x[:, 1])
    assert np.allclose(samples.mean(), mean,
                       atol=5 * np.sqrt(np.diag(cov) / n))
    assert np.allclose(samples.quantile(0.5), mean,
                       atol=10 * np.sqrt(np.diag(cov) / n))
    assert np.all(samples.quantile(0.5) == samples.median())


@pytest.mark.mpi_skip
@pytest.mark.parametrize('suffix', ['.npz', '.hdf5', '.csv', '.npy'])
def test_samples_save(suffix, tmp_path):
    # Test that samples can be saved correctly.

    filepath = tmp_path / ('samples' + suffix)

    samples = statistics.Samples(
        a=np.linspace(0, 1, 10), b=np.arange(20).reshape(10, 2),
        latex=dict(a=r'$\lambda$'))
    samples['optimized_a'] = [True] * 5 + [False] * 5

    if suffix == '.npy':
        with pytest.raises(ValueError):
            samples.save(filepath)
    else:
        if suffix == '.csv':
            with pytest.raises(ValueError):
                samples.save(filepath)
            samples.data.pop('b')
            samples.save(filepath)
        else:
            samples.save(filepath)

    if suffix in ['.npz', '.hdf5']:
        samples_read = statistics.Samples.load(filepath)
        assert samples.latex == samples_read.latex
        assert samples.meta == samples_read.meta
        for key in samples.keys:
            assert np.all(samples[key] == samples_read[key])


@pytest.mark.mpi_skip
def test_diagnostics():
    # Test that the diagnostics agree with external libraries.

    np.random.seed(42)

    n_chains = 4
    n_dim = 5
    n_steps = 10000
    rho = np.random.uniform(0.9, 1.0, size=n_dim)

    chains = np.zeros((n_chains, n_steps, n_dim))
    for i in range(1, n_steps):
        chains[:, i] = (chains[:, i - 1] * rho[np.newaxis, np.newaxis, :] +
                        np.random.normal(size=(n_chains, n_dim)))

    # Most autocorrelation times agree to within machine precision. However,
    # small number is off by less than 1%.
    assert np.allclose(
        emcee.autocorr.integrated_time(np.transpose(chains, [1, 0, 2]), tol=0),
        statistics.diagnostics.integrated_autocorrelation_time(chains),
        rtol=1e-2)

    gr_arviz = arviz.rhat({str(i): chains[:, :, i] for i in range(n_dim)},
                          method='identity')
    gr_arviz = [gr_arviz[key].values for key in gr_arviz]
    assert np.allclose(
        gr_arviz, statistics.diagnostics.gelman_rubin(chains), rtol=1e-6)


@pytest.mark.mpi_skip
@pytest.mark.parametrize('function', [
    statistics.plotting.trace, statistics.plotting.gelman_rubin,
    statistics.plotting.integrated_autocorrelation_time])
def test_plotting_diagnostics(function, tmp_path):
    # Test that the plotting works, i.e., produces a figure and doesn't crash.

    chains = statistics.Samples(
        a=np.random.random(1000), b=np.random.random(1000),
        latex=dict(a=r'$\lambda$'))
    fig = function(chains)
    assert isinstance(fig, matplotlib.figure.Figure)
    if function == statistics.plotting.trace:
        assert len(fig.axes) == 2
    else:
        assert len(fig.axes) == 1

    function([chains, chains])
    function(chains, keys=['a'], colors='red', plot_options=dict(ls=':'))
    with pytest.raises(KeyError):
        function(chains, keys=['c'])
    if function == statistics.plotting.trace:
        with pytest.raises(ValueError):
            function(chains, fig=plt.subplots(nrows=1)[0])

    function(chains, filepath=tmp_path / 'plot.pdf')
    assert (tmp_path / 'plot.pdf').is_file()


@pytest.mark.mpi_skip
def test_triangle_posterior():
    # Test that the triangle plot doesn't crash.

    samples = statistics.Samples(
        a=np.random.random(1000), b=np.random.random(1000),
        latex=dict(a=r'$\lambda$'))
    statistics.plotting.triangle_posterior(samples, colors=['red', 'blue'])


@pytest.mark.mpi_skip
def test_tabulate():
    # Test that tabulate doesn't crash.

    samples = statistics.Samples(
        a=np.random.random(1000), b=np.random.random(1000),
        latex=dict(a=r'$\lambda$'))
    samples.tabulate(use_latex=True)


def test_sort_into_grid():
    # Test that sorting into a grid works correctly.

    def f(x1, x2, x3):
        return x1 + x2**2 + x3**2

    x1 = np.linspace(0, 1, 3)
    x2 = np.linspace(1, 2, 4)
    x3 = np.linspace(2, 3, 5)
    xx1, xx2, xx3 = np.meshgrid(x1, x2, x3, indexing='ij')
    y = f(xx1, xx2, xx3)
    assert y.shape == (3, 4, 5)

    np.random.seed(42)
    idx = np.arange(np.prod(y.shape))
    np.random.shuffle(idx)
    xx1 = xx1.flatten()[idx]
    xx2 = xx2.flatten()[idx]
    xx3 = xx3.flatten()[idx]
    yy = y.flatten()[idx]

    result = statistics.samples._sort_into_grid(
        np.column_stack((xx1, xx2, xx3)), yy)
    assert np.all(x1 == result[0][0])
    assert np.all(x2 == result[0][1])
    assert np.all(x3 == result[0][2])
    assert np.all(y == result[1])


@pytest.mark.mpi_skip
def test_gelman_rubin_uneven_splits():
    # The Gelman-Rubin statistic works for chains whose length is not a
    # multiple of the number of splits.

    chain = np.random.default_rng(42).normal(size=301)
    assert np.isclose(statistics.diagnostics.gelman_rubin(chain),
                      statistics.diagnostics.gelman_rubin(chain[1:]))


def get_profile(x, y):
    # One-dimensional profile of a parameter 'a', as returned by a profiler.
    return statistics.Samples(
        a=x, log_posterior=y, optimized=np.zeros(len(x), dtype=[('a', bool)]),
        meta=dict(objective='log_posterior'))


@pytest.mark.mpi_skip
def test_interval():
    # Intervals of profiles: NaN for bounds outside the grid, a maximum at
    # the edge of the grid, and one root on a grid point.

    x = np.linspace(-1, 1, 5)
    assert np.all(np.isnan(get_profile(x, -0.5 * x**2).interval('a', 2)))

    x = np.linspace(0.1, 3, 11)
    bounds = get_profile(x, -0.5 * x**2).interval('a', 0.5)
    assert np.isnan(bounds[0][0])
    assert np.isclose(bounds[0][1], np.sqrt(1.01))

    m, s = 0.445183, 0.0862  # the threshold falls on a grid point
    x = m + s * np.linspace(-4, 4, 9)
    bounds = get_profile(x, -0.5 * ((x - m) / s)**2).interval('a', 0.5)
    assert np.allclose(bounds, [(m - s, m + s)])


@pytest.mark.mpi_skip
def test_one_dimensional_profile():
    # Profiles are plotted relative to their maximum, so that very low
    # log-likelihoods do not underflow.

    x = np.linspace(-3, 3, 7)
    fig, ax = plt.subplots()
    statistics.plotting.one_dimensional_profile(
        get_profile(x, -2000 - 0.5 * x**2), 'a', ax=ax)
    assert np.isclose(np.amax(ax.lines[0].get_ydata()), 1, atol=1e-3)


@pytest.mark.mpi_skip
def test_samples_access():
    # Rows after concatenating, single parameters as strings, copies and
    # the correlation of all parameters.

    rng = np.random.default_rng(42)
    samples = statistics.Samples(a=rng.normal(size=10),
                                 b=rng.normal(size=10), meta=dict(k=1))
    combined = statistics.Samples.concatenate([samples, samples])
    assert combined[12] == samples[2]
    assert np.isclose(samples.mean('a')[0], np.mean(samples['a']))
    assert samples.covariance('a').shape == (1, 1)
    assert samples.corrcoeff().shape == (2, 2)
    copy = samples.copy()
    copy.meta['k'] = 2
    assert samples.meta['k'] == 1


@pytest.mark.mpi_skip
def test_incomplete_grid():
    # Two-dimensional profiles need a complete grid.

    a, b = [x.ravel()[:-1] for x in np.meshgrid(np.arange(4), np.arange(4))]
    samples = statistics.Samples(
        a=a, b=b, log_posterior=-a**2 - b**2,
        optimized=np.zeros(len(a), dtype=[('a', bool), ('b', bool)]),
        meta=dict(objective='log_posterior'))
    with pytest.raises(ValueError, match='regular grid'):
        samples.profile_interpolator(['a', 'b'])
