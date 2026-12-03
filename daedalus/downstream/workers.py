"""The machinery that keeps the devices busy on large data.

    data_parallel   the shardings of a training on every local device: the model replicated, the
                    batches split along their first axis;
    Readers         reader PROCESSES that read samples from a dataset in parallel (h5py and most
                    file readers hold a lock per process, so threads alone do not read in
                    parallel), confined to their share of the CPUs;
    Prefetcher      a pool of THREADS that builds the next training batches from the cache while
                    the current step runs (memmap reads and numpy copies release the GIL), every
                    device's share of a batch put on its device by its own task;
    Writer          a thread that writes the rows of a cache being built while the devices encode
                    the next ones.
"""

import contextlib
import multiprocessing
import os
import queue
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import jax
import numpy as np

#: At most this many reader processes, whatever the workers: each holds its own loader and memory
MAX_READERS = 16
#: The environment of a reader process: the CPU, and one thread for each of its libraries. Many
#: readers on one node would otherwise each start a thread pool per core (XLA, OpenBLAS, OpenMP)
#: and exhaust the threads a job may create
READER_ENVIRONMENT = {
    'JAX_PLATFORMS': 'cpu',
    'XLA_FLAGS': '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1',
    'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
}


def default_workers() -> int:
    """The default number of workers: the CPUs this process may run on."""
    return len(os.sched_getaffinity(0))


def data_parallel():
    """The shardings (replicated, sharded) of a data-parallel training on every local device: the
    model and the optimizer state are replicated on every device, and a batch is split along its
    first (sample) axis. A jitted function of both is one program over the whole batch, which XLA
    splits across the devices and reduces where the batch is averaged."""
    mesh = jax.make_mesh((jax.device_count(),), ('batch',),
                         axis_types=(jax.sharding.AxisType.Auto,))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    sharded = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('batch'))
    return replicated, sharded


def shard(tree, sharding):
    """Put the arrays of a tree on the devices with a sharding (other leaves are kept)."""
    return jax.tree.map(
        lambda a: jax.device_put(a, sharding) if isinstance(a, (np.ndarray, jax.Array)) else a,
        tree)


@contextlib.contextmanager
def reader_environment():
    """`READER_ENVIRONMENT` for the processes started inside, which inherit it; the parent's
    environment is restored after."""
    saved = {k: os.environ.get(k) for k in READER_ENVIRONMENT}
    os.environ.update(READER_ENVIRONMENT)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k)
            else:
                os.environ[k] = v


def _confine():
    """Confine a reader process to its share of the CPUs, a block chosen by its process id, when
    there are more CPUs than `MAX_READERS`: XLA's CPU client starts a thread per CPU the process
    may run on, whatever the flags."""
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) > MAX_READERS:
        k = len(cpus) // MAX_READERS
        i = os.getpid() % MAX_READERS
        os.sched_setaffinity(0, cpus[i * k:(i + 1) * k])


_DATASET = None


def _init_reader(data: dict, split: str):
    global _DATASET
    _confine()
    jax.config.update('jax_platforms', 'cpu')
    from daedalus.downstream.data import make_dataset
    _DATASET = make_dataset(data, split)


def _read(indices, slots):
    if slots is None:
        return _DATASET.load(indices)
    return _DATASET.load(indices, slots)


def _ready():
    return os.getpid()


class Readers:
    """`workers` reader processes (at most `MAX_READERS`) over one split of a dataset: every one
    builds its own loader from the config's `data` block and reads the batches it is given.
    Spawned, never forked, since the parent holds the devices. With `workers` 0 (or 1) the reads
    run in this process instead.

    Usage: `future = readers.submit(indices, slots)`, then `future.result()` is what
    `dataset.load(indices, slots)` returns.
    """

    def __init__(self, data: dict, split: str, workers: int, dataset=None):
        self.dataset = dataset
        self.pool = None
        workers = min(int(workers), MAX_READERS)
        if workers > 1:
            self.pool = ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context('spawn'),
                initializer=_init_reader, initargs=(data, split))
            # NOTE: The processes are started at the first task, so start them here, in the
            # environment they inherit
            with reader_environment():
                self.pool.submit(_ready).result()
        else:
            from daedalus.downstream.data import make_dataset
            self.dataset = dataset if (dataset is not None) else make_dataset(data, split)
            self.inline = ThreadPoolExecutor(1)

    def submit(self, indices, slots=None):
        indices = np.asarray(indices)
        slots = None if (slots is None) else tuple(np.asarray(s) for s in slots)
        if self.pool is not None:
            return self.pool.submit(_read, indices, slots)
        return self.inline.submit(
            lambda: self.dataset.load(indices) if (slots is None)
            else self.dataset.load(indices, slots))

    def map(self, jobs, ahead: int = 4):
        """The results of the jobs (indices, slots), in order, with up to `ahead` read ahead."""
        jobs, pending = iter(jobs), []
        for job in jobs:
            pending.append(self.submit(*job))
            if len(pending) > ahead:
                yield pending.pop(0).result()
        for future in pending:
            yield future.result()

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
        else:
            self.inline.shutdown(wait=False)


class Prefetcher:
    """Training batches built ahead of the step by a pool of `workers` threads.

    Every device's share of a batch is one task, which builds it on the host (`build(indices,
    epoch)`, a tree of numpy arrays along the batch axis) and puts it on its device; the shares
    are joined into one array sharded as the step reads it. A batch is keyed (by the samples seen
    before it), so `get` returns the one `submit` started, or builds it then.
    """

    def __init__(self, build, sharding, workers: int):
        self.build, self.sharding = build, sharding
        self.pool = ThreadPoolExecutor(max_workers=max(1, workers))
        self.pending = {}

    def _share(self, indices, epoch, device):
        return jax.device_put(self.build(indices, epoch), device)

    def submit(self, key: int, indices, epoch: int):
        """Start the batch of the given indices (if it is not started yet)."""
        if key in self.pending:
            return
        indices = np.asarray(indices)
        shares = self.sharding.addressable_devices_indices_map((len(indices),))
        self.pending[key] = (len(indices), [
            self.pool.submit(self._share, indices[index[0]], epoch, device)
            for device, index in shares.items()])

    def get(self, key: int, indices, epoch: int):
        """The batch of the given indices, sharded over the devices."""
        self.submit(key, indices, epoch)
        size, futures = self.pending.pop(key)
        parts = [f.result() for f in futures]
        return jax.tree.map(
            lambda *xs: jax.make_array_from_single_device_arrays(
                (size, *xs[0].shape[1:]), self.sharding, list(xs)), *parts)

    def clear(self):
        """Drop the batches started (those running finish, unread)."""
        for _, futures in self.pending.values():
            for f in futures:
                f.cancel()
        self.pending.clear()

    def close(self):
        self.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)


class Writer:
    """Writes rows into the .npy arrays of a directory on a background thread. An array is
    allocated at its first row, from the row's dtype and shape and its number of rows `rows[name]`.

    A row goes in by a positioned write at its offset rather than through a memmap: filling a
    fresh memmap on a network file system faults its pages in one by one, several times slower.
    """

    def __init__(self, directory: Path, rows: dict):
        self.directory, self.rows, self.files = Path(directory), rows, {}
        self.queue = queue.Queue(maxsize=256)
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def put(self, name: str, index: int, row: np.ndarray):
        """Write `row` at the row `index` of the array `name`."""
        if self.error is not None:
            raise self.error
        self.queue.put((name, int(index), row))

    def _run(self):
        while (item := self.queue.get()) is not None:
            try:
                name, index, row = item
                row = np.ascontiguousarray(row)
                if name not in self.files:
                    path = self.directory / f'{name}.npy'
                    header = np.lib.format.open_memmap(
                        path, mode='w+', dtype=row.dtype, shape=(self.rows[name], *row.shape))
                    offset = header.offset
                    del header
                    self.files[name] = (os.open(path, os.O_WRONLY), offset, row.nbytes)
                fd, offset, nbytes = self.files[name]
                os.pwrite(fd, memoryview(row).cast('B'), offset + index * nbytes)
            except Exception as error:  # noqa: BLE001 (raised in the caller)
                self.error = error

    def close(self):
        self.queue.put(None)
        self.thread.join()
        for fd, _, _ in self.files.values():
            os.close(fd)
        if self.error is not None:
            raise self.error
