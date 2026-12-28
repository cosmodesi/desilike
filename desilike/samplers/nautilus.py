"""Nautilus importance nested sampling kernel."""

import logging
import multiprocessing
import os

import numpy as np

try:
    import nautilus as _nautilus
    NAUTILUS_INSTALLED = True
except ModuleNotFoundError:
    NAUTILUS_INSTALLED = False

from .base import PopulationKernel, update_kwargs


class _LocalProcessPool:
    """Local worker processes for nautilus' sampler-side tasks (training the networks of each bound, drawing points from the bounds),
    used when the MPI communicator has a single rank: nautilus trains its networks one thread each, so without a pool they run one after
    the other on one core.

    The workers are started with forkserver, not fork: a fork of the running process would copy the threads of an initialized JAX
    (which warns of deadlocks). The forkserver is a fresh interpreter that imports the driver script once, so that script must keep its
    run under ``if __name__ == '__main__':``. It is started with ``JAX_PLATFORMS=cpu``, so that importing the script there never takes a GPU.
    """

    def __init__(self, nprocesses):
        context = multiprocessing.get_context('forkserver')
        jax_platforms = os.environ.get('JAX_PLATFORMS', None)
        os.environ['JAX_PLATFORMS'] = 'cpu'
        try:
            self.pool = context.Pool(nprocesses)
        finally:
            if jax_platforms is None:
                del os.environ['JAX_PLATFORMS']
            else:
                os.environ['JAX_PLATFORMS'] = jax_platforms
        self.size = nprocesses

    def map(self, function, tasks):
        return self.pool.map(function, tasks)

    def stop_wait(self):
        pass

    def __deepcopy__(self, memo):
        # The kernel copies (one per batch of parallel runs, all on the main rank) share the worker processes.
        return self


class Nautilus(PopulationKernel):
    """Importance nested sampler via ``nautilus``.

    ``samples.attrs`` carries the evidence estimate ``logevidence`` and the effective sample size ``ess``.

    Requires two pools: one for likelihood evaluations and one for internal sampler tasks (network training, drawing points from the
    bounds). The secondary pool is created lazily on the first :meth:`run` call: over MPI it spans the ranks; on a single rank it is a
    pool of local processes (see ``sampler_processes``).

    .. rubric:: References
    - https://github.com/johannesulf/nautilus
    - https://doi.org/10.1093/mnras/stad2441
    """

    logger = logging.getLogger('Nautilus')

    # No kernel-level default: how many rows a posterior evaluation can carry is a property of
    # the likelihood, not of nautilus, so it is passed in rather than guessed here. Given one,
    # `run` sizes `n_batch` so that each rank's share is exactly that many rows.
    _batch_size = None

    def __init__(self, sampler_processes=None, **kwargs):
        """
        Parameters
        ----------
        sampler_processes : int, optional
            Number of local processes for nautilus' sampler-side tasks when the MPI communicator has a single rank (with several ranks,
            those tasks are spread over the ranks). ``None`` (default): the number of CPUs available to the process, at most 16;
            0 or 1: no pool, the tasks run serially in the main process.
        **kwargs
            Extra keyword arguments forwarded to ``nautilus.Sampler``. ``n_batch`` is derived
            from the pool in :meth:`run` unless given here.
        """
        self._sampler_processes = sampler_processes
        self._kwargs = kwargs
        self._sampler = None
        self._pool_sampler = None
        self._initialized = False

    def reset_state(self):
        self._sampler = None
        self._initialized = False

    @classmethod
    def install(cls, installer):
        installer.pip('nautilus-sampler')

    def init(self, likelihood, prior, rng, **context):
        _, self._likelihood_logpdf_with_derived = likelihood
        self._prior_logpdf, self._prior_ppf, _, _ = prior
        self._rng = rng
        self._pool = context['pool']
        self._ndim = context['ndim']
        self._output_dir = context.get('output_dir')

    def run(self, **kwargs):
        if not NAUTILUS_INSTALLED:
            raise ImportError("The 'nautilus-sampler' package is required but not installed.")

        from desilike.samplers.pool import make_pool, wait_many

        # Create the secondary pool on all MPI ranks (needed for wait_many on workers).
        if self._pool_sampler is None:
            nprocesses = 1
            if self._pool.size == 1:
                nprocesses = self._sampler_processes
                if nprocesses is None:
                    try:
                        ncpus = len(os.sched_getaffinity(0))
                    except AttributeError:
                        ncpus = os.cpu_count() or 1
                    nprocesses = min(16, ncpus)
            if nprocesses > 1:
                self.logger.info(f'Running the sampler-side tasks (network training, drawing from the bounds) on {nprocesses} local processes.')
                self._pool_sampler = _LocalProcessPool(nprocesses)
            else:
                self._pool_sampler = make_pool(self._pool.comm, batch_size=0)

        if self._pool.main:
            if not self._initialized:
                if self._output_dir is not None:
                    self._output_dir.mkdir(parents=True, exist_ok=True)  # holds nautilus.h5
                # One posterior evaluation per rank per iteration, as wide as the pool allows.
                # nautilus hands the pool `n_batch` points and `MPIPool.map` gives rank r the
                # slice tasks[r::size], so n_batch = batch_size * size makes each rank's share
                # exactly one full chunk: a single jitted call, always the same shape.
                #
                # nautilus' own default is ceil(100 / size) * size, whose per-rank share shrinks
                # as ranks are added -- 25 rows at 4 ranks, 1 at 128. That is both too wide to
                # fit at small rank counts (25 stacked P+B evaluations asked for 71.5 GiB) and
                # too narrow to amortise the jit at large ones.
                batch_size = self._pool.batch_size
                if batch_size and 'n_batch' not in self._kwargs:
                    self._kwargs['n_batch'] = int(batch_size) * self._pool.size
                    # n_batch also paces the algorithm: a new bound is placed once `n_update`
                    # (default n_live) points have been added, and the test is only made between
                    # batches. Past that, bounds land late -- nautilus' own docstring warns of
                    # it -- so at large rank counts lower `batch_size` rather than let the
                    # product run away.
                    n_update = self._kwargs.get('n_update', self._kwargs.get('n_live', 2000))
                    if self._kwargs['n_batch'] > n_update:
                        self.logger.warning(
                            f"n_batch = batch_size x nranks = {self._kwargs['n_batch']} exceeds "
                            f'n_update = {n_update}: bounds will be placed later than intended. '
                            f'Lower batch_size (or raise n_live / n_update).')
                elif batch_size is None:
                    # The silent path: the pool stacks every task a rank received into one
                    # evaluation, and how many that is comes from nautilus' n_batch rather than
                    # from anything the likelihood was sized for.
                    self.logger.warning(
                        'No batch_size given, so each rank stacks its whole share of n_batch = '
                        f"{self._kwargs.get('n_batch', 'ceil(100 / nranks) x nranks')} into a "
                        'single posterior evaluation. Pass batch_size to bound it.')
                init_kwargs = update_kwargs(
                    dict(**self._kwargs), 'nautilus',
                    prior=self._prior_ppf, likelihood=self._likelihood_logpdf_with_derived,
                    n_dim=self._ndim, pass_dict=False,
                    filepath=None if self._output_dir is None else self._output_dir / 'nautilus.h5',
                    pool=(self._pool, self._pool_sampler),
                    seed=self._rng.integers(2**32))
                self._sampler = _nautilus.Sampler(**init_kwargs)
                self._pool.stop_wait()   # release workers from init-time pool.wait()
                self._initialized = True

            self._sampler.run(**kwargs)
            samples, log_w, log_l, blobs = self._sampler.posterior(return_blobs=True)
            blobs = blobs.reshape(len(samples), -1)
            log_prior = np.array(list(self._pool.map(self._prior_logpdf, samples)))
            self._pool.stop_wait()
            self._pool_sampler.stop_wait()
            self.logger.info('Finished sampling.')
            # nautilus gives no error on its evidence estimate.
            return samples, blobs, dict(aweight=np.exp(log_w), logposterior=log_l + log_prior,
                                        attrs=dict(logevidence=float(self._sampler.log_z), ess=float(self._sampler.n_eff)))
        else:
            if not self._initialized:
                self._initialized = True
                self._pool.wait()   # serve during nautilus.Sampler.__init__
            wait_many([self._pool, self._pool_sampler])
            return None
