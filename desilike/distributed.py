"""MPI and JAX distributed-execution utilities for desilike.

Provides a thin wrapper around :mod:`mpi4py` that degrades gracefully to a
no-op stub when mpi4py is not installed (single-process mode), plus an
:func:`initialize` entry-point that wires up the global MPI communicator and
configures JAX to use the right CPU devices for this process, and :func:`pmap`,
which maps a function over a batch across MPI ranks and local JAX devices.
JAX is imported inside the functions that need it, so that this module can be
imported (and :func:`initialize` called) before JAX is.

Typical multi-process usage::

    from desilike.distributed import initialize
    initialize(nshards=4)   # call before any JAX work or desilike imports
    # ... rest of the script
"""

import os
import copy
import functools
from collections.abc import Callable
import numpy as np

_use_mpi = True

try:
    import mpi4py  # noqa: F401
except ImportError:
    _use_mpi = False

if _use_mpi:
    from mpi4py import MPI


class _Comm:
    """Stub MPI communicator for single-process (no mpi4py) mode."""

    rank = 0
    size = 1

    def Barrier(self):
        pass

    def barrier(self):
        pass

    def bcast(self, value, root=0, **kwargs):
        return copy.copy(value)

    def allgather(self, value):
        return [copy.copy(value)]

    def allreduce(self, value):
        return copy.copy(value)

    def gather(self, value, root=0):
        return [copy.copy(value)]


# Module-level communicator override set by initialize(); None means "use
# MPI.COMM_WORLD (if available) or the single-process stub".
_mpicomm = None

# Number of JAX shards per MPI process, set by initialize().
_nshards = 1


def get_nshards():
    """Return the number of JAX shards per MPI process set by :func:`initialize`."""
    return _nshards


def get_mpicomm():
    """Return the active MPI communicator.

    Resolution order:

    1. The communicator installed by :func:`initialize` (if any).
    2. ``MPI.COMM_WORLD`` when *mpi4py* is available.
    3. A single-process stub communicator otherwise.

    Returns
    -------
    MPI communicator
    """
    if _mpicomm is not None:
        return _mpicomm
    if _use_mpi:
        return MPI.COMM_WORLD
    return _Comm()


def default_mpicomm(func: Callable):
    """Decorator: inject the default MPI communicator into *func* when ``mpicomm`` is not given.

    The wrapped function must accept ``mpicomm`` as a keyword argument.
    When the caller omits it (or passes ``None``), :func:`get_mpicomm` is
    called to supply the active communicator.
    """
    @functools.wraps(func)
    def wrapper(*args, mpicomm=None, **kwargs):
        if mpicomm is None:
            mpicomm = get_mpicomm()
        return func(*args, mpicomm=mpicomm, **kwargs)
    return wrapper


def initialize(mpicomm=None, nshards: int | None=None):
    """Configure the global MPI communicator and JAX device setup.

    **Must be called before any JAX computation** (i.e. before calling
    ``jax.devices()``, running JIT-compiled functions, or importing modules
    that trigger JAX initialisation) so that ``jax_num_cpu_devices`` takes
    effect.

    Parameters
    ----------
    mpicomm : MPI communicator, optional
        The communicator to use as the process-wide default.  When ``None``
        (the default) the existing result of :func:`get_mpicomm` is kept.
    nshards : int, optional
        If provided, number of JAX CPU devices visible to *this* MPI rank.

        When greater than 1 the function performs two actions so that each
        MPI rank has its own private set of physical CPU cores:

        1. **JAX device count** — calls
           ``jax.config.update('jax_num_cpu_devices', nshards)`` to expose
           exactly ``nshards`` CPU devices to JAX on this process.

        2. **CPU affinity** — if the current affinity mask is large enough to
           accommodate all ranks (``len(available_cpus) >= nshards * size``),
           the process is pinned to the ``nshards`` consecutive CPUs that
           belong to this rank (``rank * nshards … (rank+1) * nshards - 1``
           within the available set).  When the MPI launcher has already
           performed per-rank binding (smaller affinity mask), the existing
           binding is left untouched.

    Examples
    --------
    Single-process, 4 JAX shards::

        import desilike
        desilike.distributed.initialize(nshards=4)

    4 MPI ranks, 2 JAX shards each (8 physical cores total)::

        # mpirun -n 4 python script.py
        from mpi4py import MPI
        import desilike
        desilike.distributed.initialize(MPI.COMM_WORLD, nshards=2)
    """
    global _mpicomm, _nshards

    if mpicomm is not None:
        _mpicomm = mpicomm

    _nshards = nshards
    active = get_mpicomm()
    rank = active.rank
    size = active.size

    # Assign each MPI rank its own GPU: rank 0 sees GPU 0, rank 1 sees GPU 1,
    # etc.  Must be done before JAX is imported / initialised.
    # ``rank`` is the index of this process within its node (same as the
    # global rank when there is only one node, which is the typical case here).
    os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)

    # Mirror the guard used by jax.distributed.initialize() — raise early if
    # the XLA backend is already initialised, because device-count changes and
    # CUDA_VISIBLE_DEVICES will be silently ignored at that point.
    # (ref: jax/_src/distributed.py, ~line 321)
    import jax._src.xla_bridge as _xb
    if _xb.backends_are_initialized():
        raise RuntimeError(
            'desilike.distributed.initialize() must be called before any JAX '
            'computation or calls to jax.devices() / jax.device_put(), '
            'otherwise CUDA_VISIBLE_DEVICES and jax_num_cpu_devices will have '
            'no effect.'
        )

    import jax

    if nshards is not None:
        jax.config.update('jax_num_cpu_devices', nshards)

    # CPU affinity: bind this rank to a disjoint slice of physical cores so
    # that MPI ranks do not compete for the same CPUs.
    # Skip when the MPI launcher has already performed binding (the affinity
    # mask is already narrow) or when the OS does not expose sched_setaffinity.
    if nshards is not None and hasattr(os, 'sched_getaffinity') and hasattr(os, 'sched_setaffinity'):
        available_cpus = sorted(os.sched_getaffinity(0))
        if len(available_cpus) >= nshards * size:
            cpu_slice = available_cpus[rank * nshards:(rank + 1) * nshards]
            try:
                os.sched_setaffinity(0, cpu_slice)
            except OSError:
                pass  # Not permitted in this environment (containers, some HPC setups)


@default_mpicomm
def gather(data, mpiroot=0, mpicomm=None):
    """Gather *data* from all ranks to *mpiroot* (or to all ranks when ``mpiroot`` is :data:`Ellipsis`).

    When only one rank is present the data is returned immediately without
    any MPI call.

    Parameters
    ----------
    data : array_like
        The local data to gather.  Must have the same dtype and ``shape[1:]``
        on every rank.
    mpiroot : int or Ellipsis, default 0
        Destination rank.  Pass :data:`Ellipsis` (or ``None``) to perform an
        Allgatherv — every rank receives the full concatenated result.
    mpicomm : communicator, optional
        MPI communicator.  Defaults to :func:`get_mpicomm`.

    Returns
    -------
    array or None
        The concatenated array on *mpiroot* (or on every rank when
        ``mpiroot`` is :data:`Ellipsis`).  Returns ``None`` on non-root
        ranks for a directional gather.
    """
    if mpiroot is None:
        mpiroot = Ellipsis

    # Fast path: single rank — no communication needed.
    if mpicomm.size == 1:
        return np.asarray(data)

    data = np.asarray(data)
    data = np.ascontiguousarray(data)
    shape  = data.shape
    dtype  = data.dtype

    # Sanity checks (only on the receive side to keep communication cheap).
    shapes = mpicomm.allgather(shape)
    dtypes = mpicomm.allgather(dtype)

    bad_shape = any(other_shape[1:] != shapes[0][1:] for other_shape in shapes[1:])
    bad_dtype = any(other_dtype != dtypes[0] for other_dtype in dtypes[1:])
    if bad_shape:
        raise ValueError('gather(): mismatch between shape[1:] across ranks')
    if bad_dtype:
        raise ValueError('gather(): mismatch between dtypes across ranks')

    local_length = shape[0]
    total_length = mpicomm.allreduce(local_length)
    new_shape    = (total_length,) + shape[1:]

    # Build a custom MPI datatype to handle multi-dimensional arrays without
    # exceeding the 2 GB mpi4py bytes limit.
    duplicity = int(np.prod(shape[1:], dtype='intp')) if shape[1:] else 1
    itemsize  = duplicity * dtype.itemsize
    mpi_dtype = MPI.BYTE.Create_contiguous(itemsize)
    mpi_dtype.Commit()

    counts  = np.array(mpicomm.allgather(local_length), dtype='i', order='C')
    offsets = np.zeros_like(counts, order='C')
    offsets[1:] = counts.cumsum()[:-1]

    if mpiroot is Ellipsis:
        recvbuffer = np.empty(new_shape, dtype=dtype, order='C')
        mpicomm.Allgatherv([data, mpi_dtype], [recvbuffer, (counts, offsets), mpi_dtype])
    else:
        recvbuffer = np.empty(new_shape, dtype=dtype, order='C') if mpicomm.rank == mpiroot else None
        mpicomm.Gatherv([data, mpi_dtype], [recvbuffer, (counts, offsets), mpi_dtype] if recvbuffer is not None else None, root=mpiroot)

    mpi_dtype.Free()
    return recvbuffer


@default_mpicomm
def scatter(data, size=None, mpiroot=0, mpicomm=None):
    """Scatter *data* from rank *mpiroot* to all ranks.

    Parameters
    ----------
    data : array_like or None
        Array to scatter, present only on rank *mpiroot*.  Non-root ranks
        should pass ``None``.
    size : int, optional
        Number of rows the *calling* rank should receive.  When ``None``
        the rows are divided as evenly as possible.
    mpiroot : int, optional
        Sending rank.  Default is 0.
    mpicomm : communicator, optional
        MPI communicator.  Defaults to :func:`get_mpicomm`.

    Returns
    -------
    array
        The local slice on each rank.
    """
    if mpicomm.size == 1:
        return np.asarray(data)

    # Exchange metadata
    if mpicomm.rank == mpiroot:
        data = np.ascontiguousarray(np.asarray(data))
        shape_and_dtype = (data.shape, data.dtype)
    else:
        shape_and_dtype = None
    shape, dtype = mpicomm.bcast(shape_and_dtype, root=mpiroot)

    # Compute per-rank sizes
    if size is not None:
        counts = np.array(mpicomm.allgather(size), dtype='i', order='C')
    else:
        total  = shape[0]
        counts = np.array([
            (rank_idx + 1) * total // mpicomm.size - rank_idx * total // mpicomm.size
            for rank_idx in range(mpicomm.size)
        ], dtype='i', order='C')

    offsets = np.zeros_like(counts, order='C')
    offsets[1:] = counts.cumsum()[:-1]

    local_size = int(counts[mpicomm.rank])
    local_shape = (local_size,) + shape[1:]
    recvbuffer = np.empty(local_shape, dtype=dtype, order='C')

    duplicity = int(np.prod(shape[1:], dtype='intp')) if shape[1:] else 1
    itemsize  = duplicity * dtype.itemsize
    mpi_dtype = MPI.BYTE.Create_contiguous(itemsize)
    mpi_dtype.Commit()

    if mpicomm.rank != mpiroot:
        data = np.empty(0, dtype=dtype, order='C')

    mpicomm.Scatterv([data, (counts, offsets), mpi_dtype], [recvbuffer, mpi_dtype], root=mpiroot)
    mpi_dtype.Free()
    return recvbuffer


@default_mpicomm
def send(data, dest, tag=0, mpicomm=None):
    """Send *data* array to rank *dest*.

    Parameters
    ----------
    data : array_like
        Array to send.
    dest : int
        Destination rank.
    tag : int, optional
        Message tag.  Default is 0.
    mpicomm : communicator, optional
        MPI communicator.  Defaults to :func:`get_mpicomm`.
    """
    data = np.ascontiguousarray(np.asarray(data))
    shape, dtype = data.shape, data.dtype
    mpicomm.send((shape, dtype), dest=dest, tag=tag)
    if data.size:
        duplicity = int(np.prod(shape[1:], dtype='intp')) if shape[1:] else 1
        itemsize  = duplicity * dtype.itemsize
        mpi_dtype = MPI.BYTE.Create_contiguous(itemsize)
        mpi_dtype.Commit()
        mpicomm.Send([data, mpi_dtype], dest=dest, tag=tag)
        mpi_dtype.Free()


@default_mpicomm
def recv(source=None, tag=0, mpicomm=None):
    """Receive an array from rank *source*.

    Parameters
    ----------
    source : int, optional
        Source rank.  ``None`` accepts from any source (``MPI.ANY_SOURCE``).
    tag : int, optional
        Message tag.  Default is 0.
    mpicomm : communicator, optional
        MPI communicator.  Defaults to :func:`get_mpicomm`.

    Returns
    -------
    array
        The received array.
    """
    if source is None:
        source = MPI.ANY_SOURCE
    shape, dtype = mpicomm.recv(source=source, tag=tag)
    data = np.empty(shape, dtype=dtype, order='C')
    if data.size:
        duplicity = int(np.prod(shape[1:], dtype='intp')) if shape[1:] else 1
        itemsize  = duplicity * dtype.itemsize
        mpi_dtype = MPI.BYTE.Create_contiguous(itemsize)
        mpi_dtype.Commit()
        mpicomm.Recv([data, mpi_dtype], source=source, tag=tag)
        mpi_dtype.Free()
    return data


@default_mpicomm
def pmap(fn, backend='mpi_and_jax', mpicomm=None):
    """Return a batched version of *fn*, distributed across MPI ranks and/or local JAX devices.

    Like :func:`jax.vmap`, ``pmap(fn)`` returns ``mapped(*args)`` that maps *fn* over the
    **leading (batch) axis 0** of every array leaf of its pytree arguments, and returns
    *fn*'s output as a pytree with the same leading batch axis.  On top of ``vmap`` it adds
    distribution: the batch is split across MPI ranks (outer) and local JAX devices (inner).

    * ``'jax'``         — shard the full batch across local JAX devices via
      :func:`jax.experimental.shard_map`; each device runs :func:`jax.vmap` on its slice.
    * ``'mpi'``         — split the batch across MPI ranks; each rank runs ``jax.vmap`` on a
      single device, then outputs are gathered (Allgatherv) so every rank holds the full result.
    * ``'mpi_and_jax'`` *(default)* — MPI outer loop + JAX inner loop: each rank takes a
      contiguous slice and fans it out across its local devices via ``shard_map``.

    Sub-batches whose size is not a multiple of the local device count are zero-padded before
    sharding; the padding is stripped from the output, so it never affects the result.  On a
    single-device, single-rank machine all three backends reduce to a plain ``vmap``.

    Parameters
    ----------
    fn : callable
        Function ``fn(*unbatched_args) -> output``.  Both inputs and output may be arbitrary
        pytrees; every array leaf of ``*args`` must share the same leading batch size ``N``.
    backend : {'jax', 'mpi', 'mpi_and_jax'}, optional
        Parallelism strategy.  Default is ``'mpi_and_jax'``.
    mpicomm : MPI communicator, optional
        Communicator for the ``'mpi'`` / ``'mpi_and_jax'`` backends.  Defaults to
        :func:`get_mpicomm`.

    Returns
    -------
    callable
        ``mapped(*args) -> output`` where every array leaf of ``args`` is batched on axis 0,
        and the returned pytree carries the batch on axis 0.  For the MPI backends the result
        is identical on all ranks (Allgatherv semantics).

    Examples
    --------
    ::

        eval_batch = pmap(lambda x: {'sq': x**2, 'sum': jnp.sum(x)})
        out = eval_batch(jnp.arange(1000.))   # out['sq'].shape == (1000,), out['sum'].shape == (1000,)

        # Vectorise a compiled likelihood over a batch of parameter dicts:
        pipe = build(my_likelihood)
        logpdf = pmap(pipe)({'omega_m': jnp.linspace(0.2, 0.4, 1000)})
    """
    import jax
    import jax.numpy as jnp

    valid_backends = ('jax', 'mpi', 'mpi_and_jax')
    if backend not in valid_backends:
        raise ValueError(f'pmap(): backend must be one of {valid_backends}, got {backend!r}')

    try:  # jax >= 0.8.0
        from jax import shard_map
        shard_map_kwargs = {'check_vma': False}
    except ImportError:  # older jax
        from jax.experimental.shard_map import shard_map
        shard_map_kwargs = {'check_rep': False}
    from jax.sharding import Mesh, PartitionSpec, NamedSharding
    from jax import tree_util

    devices = jax.local_devices()
    ndevices = len(devices)
    mesh = Mesh(np.array(devices), ('batch',))
    batch_sharding = NamedSharding(mesh, PartitionSpec('batch'))

    vmapped_fn = jax.vmap(fn)
    vmapped_fn_jit = jax.jit(vmapped_fn)

    # The jitted shard_map'd function and the output treedef, keyed on the per-element input structure (treedef, and each leaf's
    # non-batch shape and dtype), so that they are built once and reused across calls and batch sizes (jax.jit caches compilation
    # by shape).
    sharded_cache = {}

    def run_sharded(sub_args, sub_size, signature):
        """Run *sub_args* (batch size *sub_size*) through shard_map, zero-padded to a multiple of the number of devices."""
        if sub_size == 0:
            return vmapped_fn_jit(*sub_args)   # an empty batch: a plain vmap preserves the output structure
        if signature not in sharded_cache:
            treedef, leaf_signatures = signature
            dummy = [jax.ShapeDtypeStruct((1,) + shape, np.dtype(dtype)) for shape, dtype in leaf_signatures]
            out_struct = jax.eval_shape(vmapped_fn, *tree_util.tree_unflatten(treedef, dummy))
            in_specs = tree_util.tree_unflatten(treedef, [PartitionSpec('batch')] * len(leaf_signatures))
            out_specs = tree_util.tree_map(lambda _: PartitionSpec('batch'), out_struct)
            sharded = jax.jit(shard_map(vmapped_fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, **shard_map_kwargs))
            sharded_cache[signature] = sharded
        sharded = sharded_cache[signature]
        remainder = sub_size % ndevices
        if remainder:
            npad = ndevices - remainder
            sub_args = tree_util.tree_map(lambda leaf: jnp.concatenate([leaf, jnp.zeros((npad,) + leaf.shape[1:], dtype=leaf.dtype)], axis=0), sub_args)
        sub_args = tree_util.tree_map(lambda leaf: jax.device_put(leaf, batch_sharding), sub_args)
        out = sharded(*sub_args) if isinstance(sub_args, tuple) else sharded(sub_args)
        return tree_util.tree_map(lambda leaf: leaf[:sub_size], out)

    def mapped(*args):
        leaves, in_treedef = tree_util.tree_flatten(args)
        if not leaves:
            raise ValueError('pmap(): no array arguments to map over')
        leaves = [jnp.asarray(leaf) for leaf in leaves]
        batch_size = leaves[0].shape[0]
        if any(leaf.shape[0] != batch_size for leaf in leaves):
            raise ValueError('pmap(): all batched leaves must share the same leading (batch) axis size')
        args = tree_util.tree_unflatten(in_treedef, leaves)
        signature = (in_treedef, tuple((tuple(leaf.shape[1:]), leaf.dtype.str) for leaf in leaves))

        if backend == 'jax':
            return run_sharded(args, batch_size, signature)

        # With 'mpi' / 'mpi_and_jax', the batch is split across ranks, run locally and gathered on every rank.
        rank, nranks = mpicomm.rank, mpicomm.size
        local_start = rank * batch_size // nranks
        local_stop = (rank + 1) * batch_size // nranks
        local_args = tree_util.tree_map(lambda leaf: leaf[local_start:local_stop], args)

        if backend == 'mpi_and_jax':
            local_out = run_sharded(local_args, local_stop - local_start, signature)
        else:  # 'mpi'
            local_out = vmapped_fn_jit(*local_args)

        out_leaves, out_treedef = tree_util.tree_flatten(local_out)
        gathered = [jnp.asarray(gather(np.asarray(leaf), mpiroot=Ellipsis, mpicomm=mpicomm)) for leaf in out_leaves]
        return tree_util.tree_unflatten(out_treedef, gathered)

    return mapped
