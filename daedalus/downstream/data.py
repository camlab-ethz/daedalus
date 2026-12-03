"""The data loaders of the downstream tasks.

A data loader is a `Dataset`: ONE split ('train', 'validation' or 'test') of pairs of functions
(u_inp, u_out) on point clouds. The training code (`daedalus/downstream/train.py`) only ever

    - builds one loader per split with `make_dataset(configs['data'], split)`,
    - reads its class or instance attributes `channels_inp` and `channels_out`,
    - calls `len(dataset)`, and
    - calls `dataset.load(indices)` with integer indices in [0, len(dataset)),

so any class that does these things the way `Dataset` describes works with the rest of the code.
A time-dependent task (a loader with a `time` attribute, see `TimePairing`) also gets
`dataset.load(indices, times)`, with the input and output snapshots of every sample.

A config selects its loader by the `loader` key of its `data` block: the name of a loader
registered here ('grid', 'cloud' or 'template'), or the import path of a class of your own
('my_package.my_module:MyDataset'). The other keys of the block are passed to the constructor as
keyword arguments.

Three loaders are included:

    - `GridDataset` ('grid'): functions on a regular grid shared by all samples, in one HDF5 or
      netCDF4 file.
    - `CloudDataset` ('cloud'): functions on unstructured point clouds, shared by all samples or
      one per sample, in one HDF5 or netCDF4 file.
    - `TemplateDataset` ('template'): dummy samples generated on the fly; the minimal example to
      copy when writing a loader of your own.
"""

import importlib
from abc import ABC, abstractmethod

import numpy as np

#: The splits of a downstream task
SPLITS = ('train', 'validation', 'test')
#: The marching strategies of a time-dependent task: what the processor predicts
MARCHINGS = ('output', 'residual', 'derivative')

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def _splitmix64(x: np.ndarray) -> np.ndarray:
    """A well-mixed 64-bit hash of `x` (the splitmix64 finalizer; wrapping on purpose)."""
    with np.errstate(over='ignore'):
        h = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return h ^ (h >> np.uint64(31))


class TimePairing:
    """The (input, output) snapshot pairs of a time-dependent task (the all2all training of RIGNO).

    A task covers the snapshots from t_lo to t_hi of every sample. Instead of the single pair
    (t_lo, t_hi), the training draws pairs (t_inp, t_out) at every lead time up to a window, and
    the processor is conditioned on the lead time: it learns a time-continuous operator, which a
    rollout then applies step after step. All three settings are in snapshot indices:

        training_window: the largest lead time t_out - t_inp of a training pair, at most the span
            t_hi - t_lo (the whole span admits the direct jump);
        downsample_factor: the stride d over the time axis: only t_lo, t_lo + d, t_lo + 2d, ...
            are read; it must divide the span and the window. These snapshots are the slots;
        inference_window: the lead time of one application in a rollout from t_lo to t_hi, a
            multiple of d (d: plain autoregression; the span: one direct jump).

    One epoch draws ONE pair per sample: the input slot uniformly, then the stride uniformly among
    those it admits, from a hash of (sample, epoch), so that nothing is stored and a batch mixes
    input times and lead times. The lead time given to the processor is normalized by the span,
    in (0, 1].
    """

    def __init__(self, t_lo: int, t_hi: int, training_window: int, downsample_factor: int = 1,
                 inference_window: int | None = None):
        d, span = int(downsample_factor), int(t_hi - t_lo)
        w = span if training_window is None else int(training_window)
        iw = d if inference_window is None else int(inference_window)
        assert span > 0, f'the time span [{t_lo}, {t_hi}] is empty'
        assert span % d == 0, f'downsample_factor {d} must divide the span {span}'
        assert w % d == 0 and d <= w <= span, (
            f'training_window {w} must be a multiple of downsample_factor {d} in [{d}, {span}]')
        assert iw % d == 0 and d <= iw <= span, (
            f'inference_window {iw} must be a multiple of downsample_factor {d} in [{d}, {span}]')
        self.t_lo, self.t_hi, self.d = int(t_lo), int(t_hi), d
        self.steps = span // d
        self.max_stride = w // d
        self.window_steps = iw // d
        self.unit_lead_time = d / span

    @property
    def times(self) -> np.ndarray:
        """The snapshot index of every slot [steps + 1]."""
        return self.t_lo + self.d * np.arange(self.steps + 1)

    def draw(self, rows, epoch: int):
        """The pair of every sample `rows` (absolute indices) at an epoch: (slot_inp, slot_out,
        normalized lead time)."""
        with np.errstate(over='ignore'):
            base = np.asarray(rows, np.uint64) + np.uint64(epoch + 1) * _GOLDEN
        slot = (_splitmix64(base) % np.uint64(self.steps)).astype(np.int64)
        with np.errstate(over='ignore'):
            seed = _splitmix64(base * np.uint64(self.steps) + slot.astype(np.uint64))
        available = np.minimum(self.max_stride, self.steps - slot).astype(np.uint64)
        stride = 1 + (seed % available).astype(np.int64)
        return slot, slot + stride, (stride * self.unit_lead_time).astype(np.float32)

    def __repr__(self):
        return (f'TimePairing(snapshots {self.t_lo}..{self.t_hi} every {self.d}, '
                f'{self.steps} steps, training window {self.max_stride} steps, '
                f'inference window {self.window_steps} steps)')


class Dataset(ABC):
    """The interface of a data loader: one split of pairs (u_inp, u_out) of functions.

    To write a loader:

    1. Subclass `Dataset`, and give it a `name` to register it under that name (a loader outside
       this package can also be selected by its import path instead).
    2. Set `channels_inp` and `channels_out`, the numbers of input and output functions (as
       class attributes, or on the instance in `__init__`).
    3. Take the split as the first argument of `__init__`, and the keys of the config's `data`
       block (all but `loader`) as keyword arguments. These include the sizes of the splits,
       `training_size`, `validation_size` and `test_size`, which a file-based loader can pass to
       `split_rows`.
    4. Implement `__len__`, the number of samples in the split, and `load`.

    `load(indices)` takes an integer array of indices in [0, len(self)) and returns three float32
    numpy arrays, all for the same samples and in the order of `indices`:

        x:     [B, N, D] the coordinates of the points;
        u_inp: [B, N, channels_inp] the input functions at the points;
        u_out: [B, N, channels_out] the output functions at the SAME points.

    Assumptions the rest of the code makes:

    - The input and the output functions of a sample are given on the same points. (A function
      known on other points must be interpolated to them, or its missing values marked by NaN.)
    - D is 2 or 3. The shipped backbones are 3D models, and a 2D cloud is read as the plane z = 0.
    - N is the same for every sample of every split, so that batches can be stacked: subsample a
      larger or irregular cloud to a fixed number of points (the file loaders do it with
      `space_size`). N may differ between experiments.
    - The coordinates are best normalized to about [-1, 1]^D: the partitions and their
      normalization are scale-free, but the attention of the processor reads the positions of
      the partitions with frequencies tuned to that domain.
    - The values are raw, in physical units: the training normalizes every channel by its mean
      and standard deviation over the training split, and the predictions are de-normalized.
    - A NaN value marks a point where a function has no value (e.g. a field defined on part of
      the domain): the encoder ignores it, and the errors and the losses skip it.
    - The three splits are disjoint, and a sample is the same at every call (`load` is
      deterministic), so that the validation and the test errors are comparable across epochs and
      runs.
    - `load` is called once per batch, synchronously, so it should be cheap: read only the rows
      it is asked for, and keep files open.
    """

    #: The name a config selects the loader by (None: not registered)
    name: str = None
    #: The numbers of input and output channels
    channels_inp: int
    channels_out: int
    #: The time pairing of a time-dependent task (`TimePairing`), or None. A time-dependent
    #: loader also sets `evolving`, the input channel of every output channel (the state the
    #: outputs step; the other inputs are static), and its `load(indices, slots)` takes the input
    #: and output slots [B] of every sample as a pair of arrays.
    time: TimePairing | None = None
    evolving: tuple | None = None
    #: The input channels of a time-dependent task that do not change with time (e.g. a
    #: coefficient field): the cache encodes them once per sample instead of once per snapshot
    static: tuple = ()

    _REGISTRY: dict = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.name is not None:
            Dataset._REGISTRY[cls.name] = cls

    @abstractmethod
    def __len__(self) -> int:
        """The number of samples in the split."""

    @abstractmethod
    def load(self, indices) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The samples at `indices` as (x [B, N, D], u_inp [B, N, C_in], u_out [B, N, C_out])."""

    def pairs(self, indices, epoch: int):
        """The training pairs of the samples `indices` at an epoch of a time-dependent task:
        (slot_inp [B], slot_out [B], normalized lead time [B]) (see `TimePairing.draw`)."""
        return self.time.draw(self.pair_keys(indices), epoch)

    def pair_keys(self, indices) -> np.ndarray:
        """A distinct integer per sample of the split, which keys its pairs."""
        return np.asarray(indices)

    @staticmethod
    def split_rows(split: str, n: int, training_size: int, validation_size: int,
                   test_size: int) -> np.ndarray:
        """The rows of a split of a dataset of `n` rows.

        The rows are laid out as the test set (the first `test_size` rows), then the validation
        set (the next `validation_size` rows), then the training set (up to `training_size` of the
        remaining rows), so that the held-out rows do not change with `training_size`. Shuffle the
        rows of your file beforehand if their order is not random.
        """
        assert split in SPLITS, f'unknown split {split!r}; one of {SPLITS}'
        start = {'test': 0, 'validation': test_size, 'train': test_size + validation_size}[split]
        size = {'test': test_size, 'validation': validation_size, 'train': training_size}[split]
        rows = np.arange(start, min(start + size, n))
        assert len(rows) > 0, f'the {split} split of a dataset of {n} rows is empty'
        return rows


def make_dataset(configs: dict, split: str) -> Dataset:
    """The loader of one split, from the `data` block of a config.

    Args:
        configs: The `data` block: `loader`, a registered name or 'package.module:Class', and the
            keyword arguments of the loader's constructor.
        split: 'train', 'validation' or 'test'.
    """
    configs = dict(configs)
    loader = configs.pop('loader')
    if ':' in loader:
        module, attr = loader.split(':')
        cls = getattr(importlib.import_module(module), attr)
    else:
        assert loader in Dataset._REGISTRY, (
            f'unknown loader {loader!r}; registered: {sorted(Dataset._REGISTRY)}')
        cls = Dataset._REGISTRY[loader]
    return cls(split, **configs)


def parse_channel(channel) -> tuple[str, int]:
    """A channel of a config, 'name' or ['name', component], as (variable, component)."""
    if isinstance(channel, str):
        return channel, 0
    variable, component = channel
    return str(variable), int(component)


class _FileDataset(Dataset):
    """The machinery shared by the loaders of one HDF5 (or netCDF4) file.

    A sample is a row of the file: every variable has the samples on its first axis. Its layout
    after that is found from its shape: an optional time axis, the points (one axis for a cloud,
    one per spatial dimension for a grid), and an optional last axis of components. A channel is
    a variable and one of its components (0 for a variable without components). All the variables
    must have the same number of rows.

    Subclasses set `point_shape`, the shape of the points of a snapshot, in `setup`, and implement
    `points`.

    Args:
        split: 'train', 'validation' or 'test'.
        path: The path of the file (relative to the directory you run from, or absolute).
        inputs: The input channels, each 'name' or ['name', component].
        outputs: The output channels, each 'name' or ['name', component].
        training_size, validation_size, test_size: The sizes of the splits (see `split_rows`).
        space_size: The number of points to keep per sample: a fixed random subset, seeded by the
            row, shared by its inputs and outputs and the same at every call. None keeps all the
            points.
        input_time_index: The snapshot the inputs are read at (negative counts from the end).
        output_time_index: The snapshot the outputs are read at (negative counts from the end).
            A variable without a time axis ignores both.
        time: A time-dependent task (`TimePairing`): the keys `training_window`,
            `downsample_factor` and `inference_window`, over the snapshots from
            `input_time_index` to `output_time_index`. Every output channel must also be an input
            channel (the state it steps); the inputs without a time axis are static fields. None
            maps the input snapshot to the output snapshot alone.
    """

    #: The shape of the points of one snapshot: (N,) for a cloud, (Nx, Ny(, Nz)) for a grid
    point_shape: tuple

    def __init__(self, split: str, path: str, inputs: list, outputs: list, training_size: int,
                 validation_size: int, test_size: int, space_size: int | None = None,
                 input_time_index: int = 0, output_time_index: int = -1,
                 time: dict | None = None):
        import h5py
        self.file = h5py.File(path, 'r')
        self.inputs = [parse_channel(c) for c in inputs]
        self.outputs = [parse_channel(c) for c in outputs]
        self.channels_inp, self.channels_out = len(self.inputs), len(self.outputs)
        self.times = (input_time_index, output_time_index)
        self.space_size = space_size
        self.setup()
        self.layouts = {v: self.layout(v) for v, _ in self.inputs + self.outputs}
        n_rows = {self.file[v].shape[0] for v in self.layouts}
        assert len(n_rows) == 1, f'the variables have different numbers of rows: {n_rows}'
        self.rows = self.split_rows(
            split, n_rows.pop(), training_size, validation_size, test_size)
        if time is not None:
            lengths = {self.file[v].shape[1] for v, _ in self.inputs + self.outputs
                       if self.layouts[v][0]}
            assert len(lengths) == 1, f'the variables have different time axes: {lengths}'
            T = lengths.pop()
            t_lo, t_hi = (t % T for t in self.times)
            self.time = TimePairing(t_lo, t_hi, **time)
            assert all(c in self.inputs for c in self.outputs), (
                'every output channel of a time-dependent task must be an input channel')
            self.evolving = tuple(self.inputs.index(c) for c in self.outputs)
            self.static = tuple(i for i, (v, _) in enumerate(self.inputs)
                                if not self.layouts[v][0])

    def setup(self):
        """Read the geometry of the file and set `point_shape`."""
        raise NotImplementedError

    def points(self, row: int) -> np.ndarray:
        """The normalized coordinates [N, D] of a row."""
        raise NotImplementedError

    def layout(self, variable: str) -> tuple[bool, bool]:
        """Whether a variable [M, (T,) *point_shape, (C)] has a time axis and a components axis."""
        assert variable in self.file, f'no variable {variable!r} in {self.file.filename}'
        shape, p = self.file[variable].shape[1:], len(self.point_shape)
        if shape[len(shape) - p:] == self.point_shape:
            components, rest = False, shape[:len(shape) - p]
        elif shape[len(shape) - p - 1:-1] == self.point_shape:
            components, rest = True, shape[:len(shape) - p - 1]
        else:
            raise ValueError(f'{variable!r} of shape {self.file[variable].shape} does not hold '
                             f'the points {self.point_shape} on its last axes')
        assert len(rest) <= 1, f'{variable!r} has more than one axis besides rows and points'
        return len(rest) == 1, components

    def __len__(self) -> int:
        return len(self.rows)

    def pair_keys(self, indices) -> np.ndarray:
        return self.rows[np.asarray(indices)]

    def read(self, row: int, variable: str, component: int, time_index: int) -> np.ndarray:
        """The values [N] of one channel of a row at a time index."""
        time, components = self.layouts[variable]
        a = self.file[variable]
        a = np.asarray(a[row, time_index] if time else a[row], np.float32)
        if components:
            return a[..., component].reshape(-1)
        assert component == 0, f'{variable!r} has no components, but component {component} is read'
        return a.reshape(-1)

    def load(self, indices, slots=None):
        """The samples at `indices`, the inputs at the first snapshot and the outputs at the last,
        or with `slots` (slot_inp [B], slot_out [B]) at those slots of the time pairing."""
        xs, us_inp, us_out = [], [], []
        indices = np.asarray(indices)
        if slots is None:
            t_inp = t_out = None
        else:
            t_inp, t_out = (self.time.times[np.asarray(s)] for s in slots)
        for i, row in enumerate(self.rows[indices]):
            row = int(row)
            x = self.points(row)
            ti = self.times[0] if (t_inp is None) else int(t_inp[i])
            to = self.times[1] if (t_out is None) else int(t_out[i])
            u_inp = np.stack([self.read(row, v, c, ti) for v, c in self.inputs], -1)
            if (ti == to) and (self.evolving is not None):
                # NOTE: The outputs of a time-dependent task are inputs: read once at one slot
                u_out = u_inp[:, list(self.evolving)]
            else:
                u_out = np.stack([self.read(row, v, c, to) for v, c in self.outputs], -1)
            if (self.space_size is not None) and (self.space_size < x.shape[0]):
                # NOTE: The subset is seeded by the row, so that a sample always has the same
                # points
                rng = np.random.default_rng(row)
                sel = np.sort(rng.choice(x.shape[0], self.space_size, replace=False))
                x, u_inp, u_out = x[sel], u_inp[sel], u_out[sel]
            xs.append(x)
            us_inp.append(u_inp)
            us_out.append(u_out)
        return np.stack(xs), np.stack(us_inp), np.stack(us_out)


class GridDataset(_FileDataset):
    """Functions on a regular grid, shared by every sample, in one HDF5 or netCDF4 file.

    File layout (M samples, T snapshots, C components):

        x: [Nx], y: [Ny] (and z: [Nz] in 3D)   the 1D axes of the grid
        <variable>: [M, Nx, Ny(, Nz)]          one snapshot per sample, or
                    [M, T, Nx, Ny(, Nz)]       a time series per sample,
                    optionally with a last axis of components [..., C]

    Every axis is normalized to [-1, 1] on its own, and the points are the grid in C order (the
    order of `field.ravel()` for a field [Nx, Ny(, Nz)]). A channel of the config is a variable
    name, or ['name', component] for a variable with components.

    Config (the `data` block; see `_FileDataset` for the arguments):

        {"loader": "grid", "path": "data/poisson.nc", "inputs": ["source"],
         "outputs": ["solution"], "input_time_index": 0, "output_time_index": -1,
         "space_size": null, "training_size": 1024, "validation_size": 64, "test_size": 64}
    """

    name = 'grid'

    def setup(self):
        axes = [np.asarray(self.file[a][:], np.float32) for a in ('x', 'y', 'z') if a in self.file]
        assert len(axes) in (2, 3), 'a grid file holds the 1D axes x and y (and z)'
        self.point_shape = tuple(len(a) for a in axes)
        axes = [2.0 * (a - a.min()) / (a.max() - a.min()) - 1.0 for a in axes]
        # NOTE: 'ij' indexing, so that the C-order ravel of a snapshot matches the points
        grid = np.meshgrid(*axes, indexing='ij')
        self.grid = np.stack([g.ravel() for g in grid], axis=-1).astype(np.float32)

    def points(self, row: int) -> np.ndarray:
        return self.grid


class CloudDataset(_FileDataset):
    """Functions on unstructured point clouds in one HDF5 or netCDF4 file.

    File layout (M samples, N points per sample, D dimensions, T snapshots, C components):

        x: [N, D]         one cloud shared by every sample, or
           [M, N, D]      one cloud per sample (all of the same size N), or the same with a time
           [1, 1, N, D]   axis of length one, as in the RIGNO datasets
           [M, 1, N, D]
        <variable>: [M, N] or [M, N, C]          one snapshot per sample, or
                    [M, T, N] or [M, T, N, C]    a time series per sample

    The coordinates are constant in time. Every cloud is normalized to [-1, 1] isotropically, so
    that it keeps its aspect ratio. The points need not be ordered. A channel of the config is a
    variable name, or ['name', component] for a variable with components.

    Config (the `data` block; see `_FileDataset` for the arguments):

        {"loader": "cloud", "path": "data/NS-Gauss.nc", "inputs": [["u", 0], ["u", 1]],
         "outputs": [["u", 0], ["u", 1]], "input_time_index": 0, "output_time_index": 14,
         "space_size": 16384, "training_size": 1024, "validation_size": 64, "test_size": 64}
    """

    name = 'cloud'

    def setup(self):
        x = self.file['x']
        assert x.ndim in (2, 3, 4), f'the coordinates x {x.shape} are not [(M, (1,)) N, D]'
        if x.ndim == 4:
            assert x.shape[1] == 1, f'the coordinates x {x.shape} must be constant in time'
        self.point_shape = (x.shape[-2],)
        # NOTE: The cloud is shared when `x` has no sample axis, or one of length one
        self.shared = (x.ndim == 2) or (x.ndim == 4 and x.shape[0] == 1)
        self.cloud = self.normalize(self.read_points(0)) if self.shared else None

    def read_points(self, row: int) -> np.ndarray:
        """The raw coordinates [N, D] of a row."""
        x = self.file['x']
        return {2: lambda: x[:], 3: lambda: x[row], 4: lambda: x[row, 0]}[x.ndim]()

    @staticmethod
    def normalize(x) -> np.ndarray:
        """Shift and scale points [N, D] so that they span [-1, 1] along their longest axis."""
        x = np.asarray(x, np.float32)
        lo, hi = x.min(axis=0), x.max(axis=0)
        return ((x - (lo + hi) / 2) / ((hi - lo).max() / 2)).astype(np.float32)

    def points(self, row: int) -> np.ndarray:
        return self.cloud if self.shared else self.normalize(self.read_points(row))


class TemplateDataset(Dataset):
    """A TEMPLATE loader that generates dummy samples: copy it to write your own.

    Sample i of a split is drawn from a seed of (seed, split, i), so that it is the same at every
    call and the splits are disjoint. A sample is `space_size` random points of [-1, 1]^dim, the
    input

        u = sum_k a_k sin(pi k . x + phi_k)

    over `modes` random integer wave vectors k with entries in [-frequency, frequency], and the
    output

        v = sum_k a_k / (1 + |k|^2) sin(pi k . x + phi_k),

    the solution of the screened Poisson equation (1 - Laplacian / pi^2) v = u.

    With a `time` block (see `TimePairing`), the task is time-dependent instead: the heat equation
    du/dt = Laplacian(u) / pi^2 from the input above, whose snapshot n is at time n `dt`,

        u(t) = sum_k a_k exp(-|k|^2 t) sin(pi k . x + phi_k),

    over `snapshots` snapshots, with the one channel u as the input and the output.

    Config (the `data` block):

        {"loader": "template", "dim": 2, "space_size": 1024, "modes": 8, "frequency": 3,
         "seed": 0, "training_size": 1024, "validation_size": 64, "test_size": 64}
    """

    name = 'template'
    channels_inp = 1
    channels_out = 1

    def __init__(self, split: str, training_size: int, validation_size: int, test_size: int,
                 dim: int = 2, space_size: int = 1024, modes: int = 8, frequency: int = 3,
                 seed: int = 0, time: dict | None = None, snapshots: int = 11, dt: float = 0.02):
        self.split = SPLITS.index(split)
        self.snapshots, self.dt = snapshots, dt
        if time is not None:
            self.time = TimePairing(0, snapshots - 1, **time)
            self.evolving = (0,)
        self.size = {'train': training_size, 'validation': validation_size,
                     'test': test_size}[split]
        self.dim, self.space_size = dim, space_size
        self.modes, self.frequency, self.seed = modes, frequency, seed

    def __len__(self) -> int:
        return self.size

    def sample(self, i: int, times=None):
        """The sample i of the split: (x [N, dim], u [N, 1], v [N, 1]), or of a time-dependent
        task u at the snapshots `times` (t_inp, t_out)."""
        rng = np.random.default_rng([self.seed, self.split, i])
        x = rng.uniform(-1, 1, (self.space_size, self.dim))
        k = rng.integers(-self.frequency, self.frequency + 1, (self.modes, self.dim))
        a = rng.normal(size=self.modes) / (1 + np.linalg.norm(k, axis=-1))
        phase = np.sin(np.pi * x @ k.T + rng.uniform(0, 2 * np.pi, self.modes))  # [N, modes]
        if self.time is None:
            u = phase @ a
            v = phase @ (a / (1 + np.sum(k ** 2, axis=-1)))
            return x, u[:, None], v[:, None]
        decay = np.sum(k ** 2, axis=-1)
        u, v = (phase @ (a * np.exp(-decay * t * self.dt)) for t in times)
        return x, u[:, None], v[:, None]

    def load(self, indices, slots=None):
        indices = np.asarray(indices)
        if self.time is None:
            samples = [self.sample(int(i)) for i in indices]
        else:
            t_inp, t_out = (np.full(len(indices), t) for t in (self.time.t_lo, self.time.t_hi)) \
                if (slots is None) else (self.time.times[np.asarray(s)] for s in slots)
            samples = [self.sample(int(i), (ti, to)) for i, ti, to in zip(indices, t_inp, t_out)]
        x, u_inp, u_out = zip(*samples)
        return tuple(np.stack(a).astype(np.float32) for a in (x, u_inp, u_out))
