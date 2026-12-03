"""The cache of the codes of a downstream task: the training split, for a training on cached
codes, and the validation split, for an evaluation that runs the processor and the decoder alone.

    python -m daedalus.downstream.cache --config configs/ns-gauss.json [--workers 16]

With the backbone frozen, the code of a sample does not change during the training, so a split
can be encoded ONCE and the training steps can read the codes from disk: a step then runs the
processor and the loss alone, no partitioning and no encoder, and its cost no longer depends on
the number of points. `train.py` builds the caches at its start when the config has a `cache`
block and they are missing, and reuses them otherwise; the command line above builds them ahead of
a training (e.g. on a machine with more CPUs, to read the data faster).

The build reads the samples with reader processes (`workers.Readers`), encodes them on the
devices, and writes the rows on a background thread (`workers.Writer`), so the three overlap.

WHAT IS STORED. Every training sample is encoded `variants` times, on different random partitions
(a step reads one of them at random, the cached counterpart of the fresh partitions of every step
of an uncached training); the validation once, on fixed partitions. Per partitioning (a
"geometry" row), the cache holds the coordinate frame of the partitions and their assignments (or
the `Chunks` layout), which a physical loss on the cached codes and the evaluation decode with.
The values are held in FAMILIES of rows, every row a set of channels on one geometry:

    inputs    a row per sample (per snapshot, for a time-dependent task): the input channels (the
              ones that change with time, for a time-dependent task);
    static    a row per sample: the input channels of a time-dependent task without a time axis;
    outputs   a row per sample: the output channels of a task without time;
    pairs     a row per (input snapshot, lead time) pair: the target of `residual` or `derivative`
              marching, (v - u) or (v - u) / tau. Under `output` marching the target of a pair is
              the output snapshot's row of `inputs`, so nothing more is stored.

and every row stores, per partition and channel, the value frame (shift and log scale), the
embedding and the weight w_emb of the latent loss; every geometry the weight N_p of the partitions
in the points; and every row the L1 sketch of its field (below).

STATISTICS-FREE CODES. A channel's code does not depend on the normalization: the encoder
min-max normalizes every partition, so an affine map u -> (u - m) / s leaves the embedding
unchanged and moves only the value frame (shift -> (shift - m) / s, log scale -> log scale -
log s) and the loss weights. The codes are therefore stored in the RAW frame (the fields divided
only by a fixed per-channel prescale that removes their units, the root mean square of a first
sample) and normalized when they are read (`normalize`): a change of the statistics re-encodes
nothing. The loss weights w_emb = A_p / |u|_1 and w_st = N_p / |u|_1 are recomputed from |u - m|_1,
which the L1 sketch of the row gives at any m: its sorted values cut into `L1_RUNS` runs of equal
counts, every run's lowest and highest value, count, sum and sum of absolute values. Two edge
cases keep their encoder values: an empty partition (no value in the channel) keeps the zero
frame, marked by a NaN shift, and a partition at the scale floor keeps the floor.

STORAGE. The embeddings are stored in `dtype`: float32, float16, or an 8-bit float e<E>m<M>
(a sign, E exponent and M mantissa bits, its range fitted to the embeddings, `minifloat_values`;
e0m7 is fixed point). With `codebook`, they are stored as the indices of a product codebook
instead: every embedding, on the sphere, is cut into groups of `group` dimensions, and each group
is stored as the index of its nearest of 2^`bits` centres, from a K-means per family, channel and
group fitted once on `fit_size` training rows; an embedding more than `escape_degrees` off its
code is kept as well, in `dtype`, in a side table read in its place. `frame_bits` and
`weight_bits` (null: float32) store the value frame and w_emb by uniform codes per channel over
the channel's range in the split (`quantize`): the shift with a fixed absolute step, the log scale
and w_emb with a fixed relative one.

LAYOUT. `<directory>/<signature>/`, the signature a hash of everything the codes depend on (the
data block, the backbone and its partitioner, the partitions, the chunks, the variants, the
storage, the marching and the seed), but not the statistics:

    prescale.json                 the fixed scale every family is divided by before it is encoded
    codebook.<family>.npz         with `codebook`: the product codebook of a family
    <split>/geometry.<key>.npy    per geometry row: xshift, xscale, and assignments (or centers
                                  and table of a chunked encoding)
    <split>/<family>.<key>.npy    per row: shift, scale, f (or index), w_emb, l1; n_p per geometry
    <split>/<family>.ranges.npz   with `frame_bits` / `weight_bits`: the ranges of the codes
    <split>/<family>.escape_*.npy with `codebook`: the embeddings kept beside their codes
    <split>/meta.json             written LAST: a split without it is unfinished

A lock file next to the directory makes concurrent runs of the same config wait for one build
instead of building twice. With `stage`, a run copies the splits it reads to that directory (a
disk local to the devices) before the training, in parallel threads.
"""

import argparse
import contextlib
import fcntl
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from daedalus.downstream.workers import Readers, Writer, default_workers
from daedalus.model import PNORM_SCALE_FLOOR, Chunks

#: The 8-bit floats e<E>m<M>: a sign, E exponent and M mantissa bits (E = 0 is fixed point)
MINIFLOATS = ('e0m7', 'e1m6', 'e2m5', 'e3m4', 'e4m3', 'e5m2')
#: The dtypes the embeddings can be stored in
DTYPES = ('float32', 'float16') + MINIFLOATS
#: The defaults of the `cache` block of a config
DEFAULTS = {'directory': '.cache', 'variants': 1, 'dtype': 'float16', 'batch_size': 32,
            'frame_bits': 16, 'weight_bits': 8, 'codebook': None, 'stage': None}
#: The keys of `cache.codebook`
CODEBOOK_KEYS = ('group', 'bits', 'fit_size', 'escape_degrees')
#: The arrays of a family's rows
ROW_ARRAYS = ('shift', 'scale', 'f', 'w_emb', 'l1')
#: The K-means of a product codebook runs this many Lloyd iterations, and a nearest-centre search
#: scores at most SCORE_ENTRIES embedding-centre pairs at a time
CODEBOOK_ITERATIONS = 10
SCORE_ENTRIES = 1 << 28
#: The quantization streams over the rows in chunks of about this many bytes
QUANTIZE_CHUNK = 1 << 28
LOG_FLOOR = np.float32(np.log(PNORM_SCALE_FLOOR))
#: The L1 sketch of a field cuts its sorted values into this many runs of equal counts
L1_RUNS = 32
#: The files of a staged cache are copied by this many threads at a time
STAGE_THREADS = 8
#: The base of the partitioning keys of the validation, apart from the training's
VALIDATION_KEY = 1 << 30


# ------------------------------------------------------------------------------------------------
# Settings


def settings(configs: dict) -> dict | None:
    """The `cache` block of a config with its defaults, or None without a cache."""
    if configs.get('cache') is None:
        return None
    cache = DEFAULTS | configs['cache']
    unknown = set(cache) - set(DEFAULTS)
    assert not unknown, f'unknown keys in the cache block: {unknown}'
    assert cache['dtype'] in DTYPES, f'the cache dtype must be one of {DTYPES}'
    assert cache['variants'] >= 1
    if cache['codebook'] is not None:
        assert set(cache['codebook']) == set(CODEBOOK_KEYS), (
            f'cache.codebook needs the keys {CODEBOOK_KEYS}, got {sorted(cache["codebook"])}')
    return cache


def signature(configs: dict) -> str:
    """A short hash of everything the cached codes depend on (not the statistics)."""
    cache = settings(configs)
    obj = {
        'data': configs['data'],
        'backbone': str(configs['backbone']),
        'partitioner': configs.get('partitioner', {}),
        'partitions': configs['partitions'],
        'chunks': configs.get('chunks', 1),
        'marching': configs.get('marching'),
        'seed': configs['seed'],
        'storage': {k: cache[k] for k in ('variants', 'dtype', 'frame_bits', 'weight_bits',
                                          'codebook')},
        'format': 2,
    }
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def partition_keys(seed: int, split: str, samples, variant: int) -> jax.Array:
    """The partitioning keys of samples of a split in one variant."""
    base = jax.random.fold_in(jax.random.PRNGKey(seed), variant)
    offset = 0 if (split == 'train') else VALIDATION_KEY
    return jax.vmap(lambda i: jax.random.fold_in(base, i + offset))(jnp.asarray(samples))


# ------------------------------------------------------------------------------------------------
# The rows of a split


class Rows:
    """The families of a split and the rows of a sample in each of them.

    A geometry row is g = sample * variants + variant. For a task without time, the families
    `inputs` and `outputs` have a row per geometry. For a time-dependent task (with S = steps + 1
    snapshots), `inputs` has S rows per geometry, g * S + slot; `static` one; and with
    `residual` or `derivative` marching, `pairs` has Q rows per geometry, g * Q + ordinal, the
    pairs (slot, stride) of the training window (the training split) or of stride one (the
    validation).
    """

    def __init__(self, dataset, split: str, variants: int, marching: str | None):
        self.dataset, self.variants = dataset, variants
        self.samples = len(dataset)
        self.geometries = self.samples * variants
        C_in, C_out = dataset.channels_inp, dataset.channels_out
        pairing = dataset.time
        self.pairing = pairing
        if pairing is None:
            self.varying, self.static, self.pairs = list(range(C_in)), [], []
            self.families = {'inputs': (1, C_in), 'outputs': (1, C_out)}
            self.slots = 1
            return
        self.static = list(dataset.static)
        self.varying = [c for c in range(C_in) if c not in self.static]
        self.slots = pairing.steps + 1
        self.families = {'inputs': (self.slots, len(self.varying))}
        if self.static:
            self.families['static'] = (1, len(self.static))
        self.pairs = []
        if marching in ('residual', 'derivative'):
            window = pairing.max_stride if (split == 'train') else 1
            self.pairs = [(slot, stride) for slot in range(pairing.steps)
                          for stride in range(1, min(window, pairing.steps - slot) + 1)]
            self.families['pairs'] = (len(self.pairs), C_out)
        self.ordinal = {pair: k for k, pair in enumerate(self.pairs)}

    def count(self, family: str) -> int:
        """The number of rows of a family."""
        return self.geometries * self.families[family][0]

    def fields(self, u: np.ndarray, marching: str | None, u_out: np.ndarray | None = None):
        """The fields of one sample, family by family: {family: [N, rows_per_geometry, C]}, from
        its inputs u (u [N, C_in], or at every snapshot [S, N, C_in] for a time-dependent task)
        and outputs (u_out [N, C_out], a task without time)."""
        if self.pairing is None:
            return {'inputs': u[:, None], 'outputs': u_out[:, None]}
        out = {'inputs': np.moveaxis(u[:, :, self.varying], 0, 1)}
        if self.static:
            out['static'] = u[0][:, None, self.static]
        if self.pairs:
            from daedalus.downstream.operator import TARGET
            evolving = list(self.dataset.evolving)
            unit = self.pairing.unit_lead_time
            out['pairs'] = np.stack([
                TARGET[marching](u[slot][:, evolving], u[slot + stride][:, evolving],
                                 np.float32(stride * unit))
                for slot, stride in self.pairs], axis=1)
        return out


# ------------------------------------------------------------------------------------------------
# The storage of the embeddings: 8-bit floats and the product codebook


def minifloat_values(dtype: str, d: int) -> np.ndarray:
    """The 128 non-negative values of the 8-bit float `dtype` (e<E>m<M>) for embeddings of
    dimension d, by code (the sign bit off), increasing: the exponent bias is set so the largest
    value just covers sqrt(d), the largest a component of an RMS-normalized embedding can be, and
    every exponent code is a number (no infinities or NaN), code 0 the subnormals. E = 0 is fixed
    point, a uniform step from 0 to sqrt(d)."""
    E, M = int(dtype[1]), int(dtype[3])
    code = np.arange(128)
    top = np.sqrt(d)
    if E == 0:
        return code * top / (2 ** M - 1)
    emax = int(np.floor(np.log2(top)))
    if (2.0 ** emax) * (2 - 2.0 ** -M) < top:
        emax += 1
    emin = emax - (2 ** E - 2)
    e, m = code >> M, code & ((1 << M) - 1)
    return np.where(e == 0, (2.0 ** emin) * m / 2 ** M, 2.0 ** (emin + e - 1) * (1 + m / 2 ** M))


def compress(f: np.ndarray, dtype: str) -> np.ndarray:
    """The embeddings as stored: float32, float16, or the code (uint8) of an 8-bit float, the
    nearest of its values, the sign in the top bit."""
    if dtype in MINIFLOATS:
        f = np.asarray(f, np.float32)
        values = minifloat_values(dtype, f.shape[-1])
        index = np.searchsorted((values[1:] + values[:-1]) / 2, np.abs(f))
        return (index | (np.signbit(f).astype(np.int64) << 7)).astype(np.uint8)
    return np.asarray(f, dtype)


def decompress(f: np.ndarray, dtype: str, d: int) -> np.ndarray:
    """The stored embeddings as float32 (float16 stays float16: it is cast on the devices)."""
    if dtype in MINIFLOATS:
        values = minifloat_values(dtype, d).astype(np.float32)
        return np.concatenate([values, -values])[np.asarray(f)]
    return np.asarray(f)


def index_dtype(bits: int):
    """The narrowest unsigned integer holding a code of `bits` bits."""
    return np.uint8 if bits <= 8 else (np.uint16 if bits <= 16 else np.uint32)


@jax.jit
def _nearest(x, c):
    dots = jnp.dot(x.astype(jnp.bfloat16), c.T.astype(jnp.bfloat16),
                   preferred_element_type=jnp.float32)
    return jnp.argmin(jnp.sum(c * c, -1)[None] - 2 * dots, -1).astype(jnp.int32)


def nearest(x: np.ndarray, c) -> np.ndarray:
    """The nearest centre [K, g] of every row of x [N, g], in fixed-size chunks of at most
    `SCORE_ENTRIES` scores (the last one padded, so it compiles once)."""
    x = np.asarray(x, np.float32)
    n = min(max(SCORE_ENTRIES // c.shape[0], 1), len(x))
    out = np.empty(len(x), np.int64)
    for i in range(0, len(x), n):
        chunk = x[i:i + n]
        m = len(chunk)
        if m < n:
            chunk = np.concatenate([chunk, np.zeros((n - m, x.shape[1]), np.float32)])
        out[i:i + m] = np.asarray(_nearest(jnp.asarray(chunk), jnp.asarray(c)))[:m]
    return out


def kmeans(x: np.ndarray, K: int, seed: int) -> np.ndarray:
    """K centres of the rows of x [N, g] (N >= K): from K distinct random rows,
    `CODEBOOK_ITERATIONS` Lloyd iterations, an empty centre keeping its place."""
    xd = jnp.asarray(x, jnp.float32)
    c = xd[np.random.default_rng(seed).choice(len(x), K, replace=False)]
    for _ in range(CODEBOOK_ITERATIONS):
        a = jnp.asarray(nearest(x, c))
        sums = jax.ops.segment_sum(xd, a, num_segments=K)
        counts = jax.ops.segment_sum(jnp.ones(len(x)), a, num_segments=K)
        c = jnp.where(counts[:, None] > 0, sums / jnp.maximum(counts, 1)[:, None], c)
    return np.asarray(c)


def on_sphere(f: np.ndarray) -> np.ndarray:
    """The rows of f [..., d] scaled to the radius sqrt(d) of the RMS-normalized embeddings."""
    norm = np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-30)
    return f / norm * np.sqrt(f.shape[-1])


def product_decode(index: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """The embeddings [..., C, d] of the indices [..., C, G] of a product codebook with centres
    [C, G, K, g], one group centre per index, put together and scaled to the sphere."""
    C, G, _, g = centres.shape
    f = centres[np.arange(C)[:, None], np.arange(G)[None, :], index.astype(np.int64)]
    return on_sphere(f.reshape(*index.shape[:-1], G * g)).astype(np.float32)


def product_encode(f: np.ndarray, centres: np.ndarray):
    """The indices [N, G] of the embeddings f [N, d] of one channel in its product codebook
    [G, K, g], and the angle in degrees between every embedding and its code."""
    G, K, g = centres.shape
    v = on_sphere(np.asarray(f, np.float32))
    index = np.stack([nearest(v[:, k * g:(k + 1) * g], centres[k]) for k in range(G)], -1)
    code = product_decode(index[:, None], centres[None])[:, 0]
    cos = np.sum(v * code, -1) / (
        np.linalg.norm(v, axis=-1) * np.linalg.norm(code, axis=-1) + 1e-30)
    angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return index.astype(index_dtype(int(np.ceil(np.log2(K))))), angle


# ------------------------------------------------------------------------------------------------
# The quantization of the value frames and the loss weights


def _ranges(arrays: dict, R: int, row_bytes: int):
    """Per channel, the [min, max] of every array of `arrays` {name: (memmap [R, P, C],
    transform, mask)} over the rows, the values taken through `transform` where `mask` holds."""
    lo = {k: np.inf for k in arrays}
    hi = {k: -np.inf for k in arrays}
    step = max(QUANTIZE_CHUNK // max(row_bytes, 1), 1)
    for r in range(0, R, step):
        for k, (a, transform, mask) in arrays.items():
            v = np.asarray(a[r:r + step])
            ok = mask(v)
            t = transform(np.where(ok, v, 1.0))
            lo[k] = np.minimum(lo[k], np.where(ok, t, np.inf).min(axis=(0, 1)))
            hi[k] = np.maximum(hi[k], np.where(ok, t, -np.inf).max(axis=(0, 1)))
    # NOTE: A channel without a single value gets the empty range [0, 0]
    return {k: np.where(np.isfinite(lo[k]), np.stack([lo[k], hi[k]]), 0.0).astype(np.float64)
            for k in arrays}


def _levels(rng: np.ndarray, bits: int, reserved: int):
    """The low end and the step of a uniform code of 2^bits - reserved levels over a range."""
    n = (1 << bits) - reserved
    return rng[0], np.where(rng[1] > rng[0], (rng[1] - rng[0]) / max(n - 1, 1), 1.0)


def _encode_uniform(v, rng, bits, reserved, mask, special):
    lo, step = _levels(rng, bits, reserved)
    n = (1 << bits) - reserved
    q = np.clip(np.round((np.where(mask, v, lo) - lo) / step), 0, n - 1)
    q = q + (1 if special == 0 else 0)
    return np.where(mask, q, special).astype(index_dtype(bits))


def _decode_uniform(q, rng, bits, reserved, special, value):
    lo, step = _levels(rng, bits, reserved)
    q = np.asarray(q).astype(np.int64)
    v = lo + (q - (1 if special == 0 else 0)) * step
    return np.where(q == special, value, v).astype(np.float32)


def quantize(directory: Path, family: str, frame_bits, weight_bits):
    """Replace a family's value frame (with `frame_bits`) and its weight w_emb (with
    `weight_bits`) by per-channel uniform codes in the narrowest unsigned integer, their ranges
    over the split in `<family>.ranges.npz`; None keeps an array in float32. The shift is uniform
    over its range (a fixed absolute step), its top code an empty partition (NaN); the log scale
    is uniform over its range (a fixed relative step), its code 0 the scale floor (and an empty
    partition's scale, which nothing reads); w_emb is uniform in its logarithm (a fixed relative
    step), its code 0 a zero weight. `dequantize` inverts it."""
    def path(k):
        return directory / f'{family}.{k}.npy'

    shift, scale = np.load(path('shift'), mmap_mode='r'), np.load(path('scale'), mmap_mode='r')
    w_emb = np.load(path('w_emb'), mmap_mode='r') if (weight_bits is not None) else None
    R, P, C = shift.shape
    arrays = {}
    if frame_bits is not None:
        arrays['shift'] = (shift, lambda v: v, np.isfinite)
        arrays['scale'] = (scale, lambda v: v, lambda v: v > LOG_FLOOR + 1e-4)
    if w_emb is not None:
        arrays['w_emb'] = (w_emb, np.log, lambda v: v > 0)
    if not arrays:
        return
    ranges = _ranges(arrays, R, P * C * 4)
    step = max(QUANTIZE_CHUNK // (P * C * 4), 1)
    for k, (a, _, mask) in arrays.items():
        bits = weight_bits if (k == 'w_emb') else frame_bits
        tmp = directory / f'{family}.{k}.tmp.npy'
        out = np.lib.format.open_memmap(tmp, mode='w+', dtype=index_dtype(bits), shape=(R, P, C))
        for r in range(0, R, step):
            v = np.asarray(a[r:r + step])
            if k == 'shift':
                out[r:r + step] = _encode_uniform(v, ranges[k], bits, 1, mask(v), (1 << bits) - 1)
            elif k == 'scale':
                ok = mask(v) & np.isfinite(shift[r:r + step])
                out[r:r + step] = _encode_uniform(v, ranges[k], bits, 1, ok, 0)
            else:
                logs = np.log(np.where(v > 0, v, 1.0))
                out[r:r + step] = _encode_uniform(logs, ranges[k], bits, 1, mask(v), 0)
        out.flush()
        del out
        tmp.replace(path(k))
    np.savez(directory / f'{family}.ranges.npz',
             frame_bits=-1 if frame_bits is None else frame_bits,
             weight_bits=-1 if w_emb is None else weight_bits, **ranges)


def dequantize(ranges, k: str, q: np.ndarray) -> np.ndarray:
    """An array of `quantize` as float32 (the stored one itself when it was kept in float32)."""
    if (ranges is None) or (k not in ranges):
        return np.asarray(q, np.float32)
    if k == 'shift':
        bits = int(ranges['frame_bits'])
        return _decode_uniform(q, ranges[k], bits, 1, (1 << bits) - 1, np.nan)
    if k == 'scale':
        return _decode_uniform(q, ranges[k], int(ranges['frame_bits']), 1, 0, LOG_FLOOR)
    w = _decode_uniform(q, ranges[k], int(ranges['weight_bits']), 1, 0, 0.0)
    return np.where(np.asarray(q) == 0, 0.0, np.exp(w)).astype(np.float32)


# ------------------------------------------------------------------------------------------------
# The raw frame and its normalization


def l1_sketch(u: jax.Array) -> jax.Array:
    """The L1 sketch [5, L1_RUNS, C] of a field u [N, C]: per channel, its finite values, sorted,
    cut into runs of equal counts (as `np.array_split`), each run's lowest and highest value,
    count, sum and sum of absolute values. An empty run is all zeros. `l1_about` reads
    |u - m|_1 off it at any m."""
    R = L1_RUNS

    def one(v):
        ok = jnp.isfinite(v)
        n = jnp.sum(ok)
        v = jnp.sort(jnp.where(ok, v, jnp.inf))
        i = jnp.arange(v.shape[0])
        q, r = n // R, n % R
        big = r * (q + 1)
        run = jnp.where(i < big, i // (q + 1), r + (i - big) // jnp.maximum(q, 1))
        run = jnp.where(i < n, run, R)
        vv = jnp.where(i < n, v, 0.0)

        def seg(op, a):
            return op(a, run, num_segments=R + 1)[:R]

        count = seg(jax.ops.segment_sum, jnp.ones_like(vv))
        lo = seg(jax.ops.segment_min, jnp.where(i < n, v, jnp.inf))
        hi = seg(jax.ops.segment_max, jnp.where(i < n, v, -jnp.inf))
        some = count > 0
        return jnp.stack([jnp.where(some, lo, 0.0), jnp.where(some, hi, 0.0), count,
                          seg(jax.ops.segment_sum, vv), seg(jax.ops.segment_sum, jnp.abs(vv))])

    return jax.vmap(one, in_axes=1, out_axes=-1)(u.astype(jnp.float32))


def l1_about(l1: np.ndarray, m: np.ndarray) -> np.ndarray:
    """|u - m|_1 [..., C] of fields from their L1 sketches [..., 5, K, C], m [C]. A run entirely
    on one side of m adds |sum - count m|; the run m falls inside is linearly interpolated between
    its two ends, where its sum is exact (|u - m|_1 is convex and linear between the values, so
    this overestimates it, by at most that run's count times its width over 4)."""
    l1 = np.asarray(l1, np.float64)
    lo, hi, n, s = l1[..., 0, :, :], l1[..., 1, :, :], l1[..., 2, :, :], l1[..., 3, :, :]
    m = np.asarray(m, np.float64)[..., None, :]
    at_lo, at_hi = s - n * lo, n * hi - s
    t = np.clip((m - lo) / np.where(hi > lo, hi - lo, 1.0), 0.0, 1.0)
    inside = at_lo + t * (at_hi - at_lo)
    return np.where(m <= lo, s - n * m, np.where(m >= hi, n * m - s, inside)).sum(-2)


def normalize(shift, scale, w_emb, n_p, l1, mean, std):
    """A raw-frame value frame and loss weights [..., P, C] as the encoder and `loss_weights`
    give them for the field normalized by (u - mean) / std [C].

    The shift and the log scale move affinely, but an empty partition (a NaN shift) keeps the zero
    frame and a partition at the scale floor keeps the floor. A_p and |u|_1 both scale by 1 / std,
    so the stored w_emb = A_p / |u|_1 becomes w_emb |u|_1 / |u - mean|_1, and w_st = N_p std /
    |u - mean|_1; both L1 norms come from the sketch, |u|_1 exactly. `w_emb`, `n_p` and `l1` may
    be None (no weights)."""
    mean, std = np.asarray(mean, np.float32), np.asarray(std, np.float32)
    empty = np.isnan(shift)
    shift_n = np.where(empty, 0.0, (shift - mean) / std).astype(np.float32)
    # NOTE: The floor with a margin for the rounding of its logarithm on the device
    floored = scale <= LOG_FLOOR + 1e-4
    scale_n = np.where(empty, 0.0, np.where(
        floored, LOG_FLOOR, np.maximum(scale - np.log(std), LOG_FLOOR))).astype(np.float32)
    if w_emb is None:
        return shift_n, scale_n, None, None
    tiny = np.finfo(np.float32).tiny
    u1_raw = np.maximum(np.asarray(l1, np.float64)[..., 4, :, :].sum(-2), tiny)
    u1 = np.maximum(l1_about(l1, mean), tiny)
    w_emb_n = (w_emb * (u1_raw / u1)[..., None, :]).astype(np.float32)
    w_st_n = (n_p * (std.astype(np.float64) / u1)[..., None, :]).astype(np.float32)
    return shift_n, scale_n, w_emb_n, w_st_n


def make_encoder(backbone, partitions: int, chunks: int):
    """The jitted encoding of the cache: `encode(x [B, N, D], u [B, N, K], keys [B])` partitions
    every sample on its key and encodes its K fields there, and returns its geometry (xshift,
    xscale, the assignments or the chunk layout) and, per field, its raw-frame code: the shift
    (NaN on a partition without a value), the log scale, the embedding, w_emb = A_p / |u|_1, N_p
    itself (w_st = N_p / |u|_1 overflows on a zero field), and the L1 sketch."""
    from daedalus.downstream.losses import partition_masses

    @eqx.filter_jit
    def encode(backbone, x, u, keys):
        def one(key, x, u):
            x, u = x[None], u[None]
            layout, s, f = backbone.encode(x, u, partitions, key, chunks)
            Ap, Np, U = partition_masses(backbone, s, x, u, layout)
            empty = (Np == 0) & (s[2] == 0) & (s[3] == 0)
            geometry = {'xshift': s[0], 'xscale': s[1]}
            if isinstance(layout, Chunks):
                geometry |= {'centers': layout.centers, 'table': layout.table}
            else:
                geometry['assignments'] = layout.astype(jnp.int32)
            code = {'shift': jnp.where(empty, jnp.nan, s[2]), 'scale': s[3],
                    'f': f.astype(jnp.float32), 'w_emb': Ap / U[:, None], 'n_p': Np,
                    'l1': l1_sketch(u[0])[None]}
            return jax.tree.map(lambda a: a[0], (geometry, code))

        return jax.vmap(one)(keys, x, u)

    return lambda x, u, keys: jax.device_get(encode(backbone, x, u, keys))


# ------------------------------------------------------------------------------------------------
# Building a split


def snapshot_job(dataset, indices):
    """The jobs that read samples `indices`: all their snapshots for a time-dependent task."""
    pairing = dataset.time
    if pairing is None:
        return indices, None
    S = pairing.steps + 1
    slots = np.tile(np.arange(S), len(indices))
    return np.repeat(indices, S), (slots, slots)


def prescale(directory: Path, fields: dict) -> dict:
    """The fixed per-channel scale of every family (the root mean square of the finite values of
    the first sample it is asked for with `fields`), kept in `prescale.json` for every later
    build and read. It makes the raw frame free of the data's units, so that the scale floor of
    the encoder, an absolute one, floors the same partitions as in the normalized frame up to the
    ratio of the two scales."""
    path = directory / 'prescale.json'
    stored = json.loads(path.read_text()) if path.exists() else {}
    missing = [k for k in fields if k not in stored]
    if missing:
        for k in missing:
            u = fields[k].reshape(-1, fields[k].shape[-1]).astype(np.float64)
            ok = np.isfinite(u)
            rms = np.sqrt((np.where(ok, u, 0.0) ** 2).sum(0) / np.maximum(ok.sum(0), 1))
            stored[k] = np.where(rms > 0, rms, 1.0).tolist()
        tmp = path.with_name('prescale.json.tmp')
        tmp.write_text(json.dumps(stored, indent=2))
        tmp.replace(path)
    return {k: np.asarray(v, np.float32) for k, v in stored.items()}


def build(directory: Path, split: str, configs: dict, dataset, backbone, workers: int,
          log=print, codebooks: dict | None = None, subset=None, raw: bool = False) -> dict:
    """Encode the split `dataset` into `directory/<split>` (or the samples `subset` of it, into
    `directory/<split>` too, for the fit of the codebooks with `raw`: float32 embeddings and no
    quantization). Returns the timing of the build."""
    cache = settings(configs)
    partitions, chunks, seed = configs['partitions'], configs.get('chunks', 1), configs['seed']
    marching = configs.get('marching') if (dataset.time is not None) else None
    V = cache['variants'] if (split == 'train') else 1
    samples = np.arange(len(dataset)) if (subset is None) else np.asarray(subset)
    rows = Rows(dataset, split, V, marching)
    M = len(samples)
    outdir = directory / split
    tmp = outdir.with_name(outdir.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    encode = make_encoder(backbone, partitions, chunks)
    dtype = 'float32' if raw else cache['dtype']
    books = {} if raw else (codebooks or {})

    # The number of rows of every array
    counts = {}
    for family, (per, C) in rows.families.items():
        for k in ROW_ARRAYS + ('index',):
            counts[f'{family}.{k}'] = M * V * per
        counts[f'{family}.n_p'] = M * V
    writer = Writer(tmp, counts | {f'geometry.{k}': M * V for k in
                                   ('xshift', 'xscale', 'assignments', 'centers', 'table')})
    escapes = {family: ([], []) for family in books}
    fields_per_sample = sum(per * C for per, C in rows.families.values())
    per_call = max(1, cache['batch_size'] // fields_per_sample)
    group = min(fields_per_sample, cache['batch_size'])
    readers = Readers(configs['data'], split, workers, dataset)
    jobs = [(samples[i:i + per_call],) for i in range(0, M, per_call)]
    t0, t_read, done, scales = time.time(), 0.0, 0, None
    try:
        for (batch,), loaded in zip(jobs, readers.map(
                [snapshot_job(dataset, b) for (b,) in jobs])):
            t_wait = time.time()
            x, u_inp, u_out = loaded
            B, S = len(batch), rows.slots
            x = x.reshape(B, S, *x.shape[1:])[:, 0]
            u_inp = u_inp.reshape(B, S, *u_inp.shape[1:])
            fields = [rows.fields(u_inp[b, 0], marching, u_out[b]) if (rows.pairing is None)
                      else rows.fields(u_inp[b], marching) for b in range(B)]
            if scales is None:
                scales = prescale(directory, fields[0])
            # Every family's fields as channels of one function, [B, N, K], prescaled
            names = list(rows.families)
            u = np.stack([np.concatenate([
                (f[k] / scales[k]).reshape(f[k].shape[0], -1) for k in names], -1)
                for f in fields]).astype(np.float32)
            t_read += time.time() - t_wait
            for v in range(V):
                keys = partition_keys(seed, split, samples[done:done + B], v)
                parts = [encode(x, u[..., c:c + group], keys)
                         for c in range(0, u.shape[-1], group)]
                geometry = parts[0][0]
                code = {k: np.concatenate([p[1][k] for p in parts], axis=2)
                        for k in ('shift', 'scale', 'f', 'w_emb', 'n_p')}
                code['l1'] = np.concatenate([p[1]['l1'] for p in parts], axis=-1)
                for b in range(B):
                    g = (done + b) * V + v
                    for k, a in geometry.items():
                        writer.put(f'geometry.{k}', g, a[b])
                    start = 0
                    for family in names:
                        per, C = rows.families[family]
                        sl = slice(start, start + per * C)
                        start += per * C

                        def cut(a):  # [P, K, ...] -> [per, P, C, ...]
                            a = a[:, sl].reshape(a.shape[0], per, C, *a.shape[2:])
                            return np.moveaxis(a, 1, 0)

                        shift, scale, f, w_emb = (cut(code[k][b]) for k in
                                                  ('shift', 'scale', 'f', 'w_emb'))
                        n_p = cut(code['n_p'][b])[0]
                        l1 = code['l1'][b][..., sl].reshape(5, L1_RUNS, per, C)
                        l1 = np.moveaxis(l1, 2, 0)
                        writer.put(f'{family}.n_p', g, n_p.astype(np.float32))
                        for r in range(per):
                            row = g * per + r
                            writer.put(f'{family}.shift', row, shift[r])
                            writer.put(f'{family}.scale', row, scale[r])
                            writer.put(f'{family}.w_emb', row, w_emb[r].astype(np.float32))
                            writer.put(f'{family}.l1', row, l1[r].astype(np.float32))
                            if family in books:
                                index, kept = [], []
                                for c in range(C):
                                    i_c, angle = product_encode(f[r][:, c], books[family][c])
                                    index.append(i_c)
                                    spec = cache['codebook']
                                    far = (angle > spec['escape_degrees']) & np.isfinite(
                                        shift[r][:, c])
                                    for p in np.flatnonzero(far):
                                        escapes[family][0].append((row * f.shape[1] + p) * C + c)
                                        kept.append(compress(f[r][p, c][None], dtype)[0])
                                escapes[family][1].extend(kept)
                                writer.put(f'{family}.index', row, np.stack(index, 1))
                            else:
                                writer.put(f'{family}.f', row, compress(f[r], dtype))
            done += B
            if (len(jobs) < 10) or ((done // per_call) % max(1, len(jobs) // 10) == 0) or \
                    (done == M):
                elapsed = time.time() - t0
                log(f'Cache: {split} {done}/{M} samples x {V} variants | {elapsed:.0f}s '
                    f'(reading {t_read:.0f}s), about {elapsed / done * (M - done):.0f}s left')
    finally:
        readers.close()
        writer.close()
    for family, (at, kept) in escapes.items():
        # NOTE: The positions (row, partition, channel) sorted, with their embeddings in order
        at = np.asarray(at, np.int64)
        order = np.argsort(at, kind='stable')
        np.save(tmp / f'{family}.escape_at.npy', at[order])
        d = backbone.encoder.latent_dim
        kept = np.asarray(kept).reshape(-1, d)[order] if len(kept) else \
            compress(np.zeros((0, d), np.float32), dtype)
        np.save(tmp / f'{family}.escape.npy', kept)
    timing = {'seconds': time.time() - t0, 'reading': t_read}
    if not raw:
        t_q = time.time()
        for family in rows.families:
            quantize(tmp, family, cache['frame_bits'], cache['weight_bits'])
        timing['quantize'] = time.time() - t_q
    meta = {'split': split, 'samples': M, 'variants': V, 'families': rows.families,
            'pairs': rows.pairs, 'varying': rows.varying, 'static': rows.static,
            'dtype': dtype, 'codebook': sorted(books), 'timing': timing,
            'bytes': int(sum(p.stat().st_size for p in tmp.glob('*.npy')))}
    (tmp / 'meta.json').write_text(json.dumps(meta, indent=2))
    shutil.rmtree(outdir, ignore_errors=True)
    tmp.rename(outdir)
    return timing


def fit_codebooks(directory: Path, configs: dict, dataset, backbone, workers: int,
                  log=print) -> dict:
    """The product codebook of every family, fitted on the training split, `<directory>/
    codebook.<family>.npz` (built once, then read): random training samples are encoded in
    float32 (partitioned as in the training split), every non-empty partition of up to
    `fit_size` of a family's rows is put on the sphere and cut into groups of `group` dimensions,
    and each group of each channel gets a K-means of 2^`bits` centres [C, G, K, g]."""
    spec = settings(configs)['codebook']
    rows = Rows(dataset, 'train', 1, configs.get('marching'))
    books = {}
    todo = [f for f in rows.families if not (directory / f'codebook.{f}.npz').exists()]
    if todo:
        t0 = time.time()
        per_sample = min(per for per, _ in rows.families.values())
        n = min(len(dataset), max(1, -(-spec['fit_size'] // max(per_sample, 1))))
        subset = np.sort(np.random.default_rng(0).permutation(len(dataset))[:n])
        log(f'Cache: fitting the codebooks of {todo} on {n} training samples')
        fit = directory / 'fit'
        build(fit, 'train', configs, dataset, backbone, workers, log, subset=subset, raw=True)
        g, K = spec['group'], 1 << spec['bits']
        rng = np.random.default_rng(1)
        for family in todo:
            f = np.load(fit / 'train' / f'{family}.f.npy', mmap_mode='r')
            shift = np.load(fit / 'train' / f'{family}.shift.npy', mmap_mode='r')
            R, P, C, d = f.shape
            assert d % g == 0, f'cache.codebook.group {g} must divide the latent dimension {d}'
            take = np.sort(rng.permutation(R)[:spec['fit_size']])
            centres = []
            for c in range(C):
                v = np.concatenate([np.asarray(f[r][np.isfinite(shift[r][:, c]), c])
                                    for r in take])
                v = on_sphere(v.astype(np.float32))
                assert len(v) >= K, (
                    f'cache.codebook: {len(v)} embeddings of {family} channel {c} cannot fit '
                    f'2^{spec["bits"]} centres; raise fit_size or lower bits')
                centres.append(np.stack([kmeans(v[:, k:k + g], K, 1000 * c + k)
                                         for k in range(0, d, g)]))
            np.savez(directory / f'codebook.{family}.npz', centres=np.stack(centres))
        shutil.rmtree(fit, ignore_errors=True)
        log(f'Cache: codebooks fitted in {time.time() - t0:.0f}s')
    for family in rows.families:
        books[family] = np.load(directory / f'codebook.{family}.npz')['centres']
    return books


@contextlib.contextmanager
def locked(path: Path):
    """An exclusive lock on `path` (created if needed) while inside: a second run of the same
    config waits for the first one's build instead of building again."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def stage(directory: Path, root: str | Path, splits) -> Path:
    """A copy of the given splits of a cache (and its prescale and codebooks) under `root`, a
    disk local to the devices, copied file by file in parallel threads; reused when it is there
    and complete. Returns the staged cache directory."""
    staged = Path(root) / directory.name
    files = [f for f in directory.iterdir() if f.is_file() and f.suffix in ('.json', '.npz')]
    for split in splits:
        meta = staged / split / 'meta.json'
        if meta.exists() and meta.read_text() == (directory / split / 'meta.json').read_text():
            continue
        shutil.rmtree(staged / split, ignore_errors=True)
        files += [f for f in (directory / split).iterdir() if f.is_file() and f.name != 'meta.json']
    (staged).mkdir(parents=True, exist_ok=True)
    for split in splits:
        (staged / split).mkdir(exist_ok=True)
    with ThreadPoolExecutor(STAGE_THREADS) as pool:
        list(pool.map(lambda f: shutil.copyfile(f, staged / f.relative_to(directory)), files))
    for split in splits:
        # NOTE: The marker of a complete split last
        shutil.copyfile(directory / split / 'meta.json', staged / split / 'meta.json')
    return staged


def ensure(configs: dict, datasets: dict, backbone, workers: int | None = None,
           log=print) -> dict:
    """The caches of the splits `datasets` {split: dataset} of a config ('train' and/or
    'validation'): opened when they are complete, built otherwise (under a lock), and staged with
    `cache.stage`. Returns {split: Codes}."""
    cache = settings(configs)
    workers = default_workers() if (workers is None) else workers
    directory = Path(cache['directory']) / signature(configs)
    with locked(directory.with_name(directory.name + '.lock')):
        directory.mkdir(parents=True, exist_ok=True)
        books = None
        for split, dataset in datasets.items():
            meta = directory / split / 'meta.json'
            if meta.exists():
                timing = json.loads(meta.read_text())['timing']
                log(f'Cache: reusing {directory / split} (built in {timing["seconds"]:.0f}s)')
                continue
            if (cache['codebook'] is not None) and (books is None):
                train = datasets.get('train')
                if train is None:
                    from daedalus.downstream.data import make_dataset
                    train = make_dataset(configs['data'], 'train')
                books = fit_codebooks(directory, configs, train, backbone, workers, log)
            log(f'Cache: building {directory / split}')
            build(directory, split, configs, dataset, backbone, workers, log, books)
    if cache['stage'] is not None:
        t0 = time.time()
        directory = stage(directory, cache['stage'], list(datasets))
        log(f'Cache: staged {list(datasets)} to {directory} in {time.time() - t0:.0f}s')
    return {split: Codes(directory, split) for split in datasets}


# ------------------------------------------------------------------------------------------------
# Reading


class Codes:
    """The codes of one split of a cache, read by row and normalized with the statistics.

    NOTE: Embeddings stored in float16 are read as they are stored and cast to float32 on the
    devices (inside the jitted step): they are most of a batch, and half the bytes halve the
    copies on the host and the transfers. The value frames and the loss weights are normalized
    on the host, in float32.
    """

    def __init__(self, directory: Path, split: str):
        self.directory = Path(directory) / split
        self.meta = json.loads((self.directory / 'meta.json').read_text())
        self.prescale = {k: np.asarray(v, np.float32) for k, v in json.loads(
            (Path(directory) / 'prescale.json').read_text()).items()}
        self.samples, self.variants = self.meta['samples'], self.meta['variants']
        self.families = {k: tuple(v) for k, v in self.meta['families'].items()}
        self.varying, self.static = self.meta['varying'], self.meta['static']
        self.ordinal = {tuple(p): k for k, p in enumerate(self.meta['pairs'])}
        self.dtype = self.meta['dtype']

        def load(name):
            return np.load(self.directory / f'{name}.npy', mmap_mode='r')

        self.geometry = {k: load(f'geometry.{k}') for k in
                         ('xshift', 'xscale', 'assignments', 'centers', 'table')
                         if (self.directory / f'geometry.{k}.npy').exists()}
        self.arrays, self.ranges, self.books, self.escapes = {}, {}, {}, {}
        for family in self.families:
            self.arrays[family] = {k: load(f'{family}.{k}') for k in ROW_ARRAYS + ('index', 'n_p')
                                   if (self.directory / f'{family}.{k}.npy').exists()}
            if (self.directory / f'{family}.ranges.npz').exists():
                self.ranges[family] = dict(np.load(self.directory / f'{family}.ranges.npz'))
            if family in self.meta['codebook']:
                self.books[family] = np.load(
                    Path(directory) / f'codebook.{family}.npz')['centres']
                self.escapes[family] = (load(f'{family}.escape_at'), load(f'{family}.escape'))

    def geometry_rows(self, samples, variants) -> np.ndarray:
        return np.asarray(samples) * self.variants + np.asarray(variants)

    def layout(self, g):
        """The geometry of the geometry rows g: (xshift, xscale) [B, P, D] and the assignments
        [B, E, 2] (or the `Chunks` layout)."""
        a = self.geometry
        frame = (np.asarray(a['xshift'][g]), np.asarray(a['xscale'][g]))
        if 'centers' in a:
            return frame, Chunks(centers=np.asarray(a['centers'][g]),
                                 table=np.asarray(a['table'][g]))
        return frame, np.asarray(a['assignments'][g])

    def read(self, family: str, rows, g, channels, mean, std, weights: bool):
        """The normalized value frame, embedding and (with `weights`) the loss weights of the
        given rows of a family (on the geometry rows g), at the given channels (None: all)."""
        p = self.prescale[family]
        p = p if (channels is None) else p[channels]
        mean, std = np.asarray(mean) / p, np.asarray(std) / p
        a, ranges = self.arrays[family], self.ranges.get(family)
        shift = dequantize(ranges, 'shift', a['shift'][rows])
        scale = dequantize(ranges, 'scale', a['scale'][rows])
        if family in self.books:
            f = product_decode(np.asarray(a['index'][rows]), self.books[family])
            at, kept = self.escapes[family]
            if len(at):
                _, P, C, d = f.shape
                for i, r in enumerate(np.atleast_1d(rows)):
                    lo, hi = np.searchsorted(at, [r * P * C, (r + 1) * P * C])
                    if hi > lo:
                        local = np.asarray(at[lo:hi]) - r * P * C
                        f[i, local // C, local % C] = decompress(kept[lo:hi], self.dtype, d)
        else:
            f = decompress(a['f'][rows], self.dtype, a['f'].shape[-1])
        w_emb = n_p = l1 = None
        if weights:
            w_emb = dequantize(ranges, 'w_emb', a['w_emb'][rows])
            n_p, l1 = np.asarray(a['n_p'][g]), np.asarray(a['l1'][rows])
        if channels is not None:
            shift, scale, f = shift[:, :, channels], scale[:, :, channels], f[:, :, channels]
            if weights:
                w_emb, n_p, l1 = w_emb[:, :, channels], n_p[:, :, channels], l1[..., channels]
        shift, scale, w_emb, w_st = normalize(shift, scale, w_emb, n_p, l1, mean, std)
        return shift, scale, f, w_emb, w_st

    def inputs(self, g, slots, stats: dict):
        """The normalized input codes (s, f) of the geometry rows g at the input slots (None for a
        task without time)."""
        mean, std = np.asarray(stats['mean_inp']), np.asarray(stats['std_inp'])
        frame, _ = self.layout(g)
        if not self.static:
            per = self.families['inputs'][0]
            rows = g * per + (0 if slots is None else np.asarray(slots))
            sh, sc, f, _, _ = self.read('inputs', rows, g, None, mean[self.varying],
                                        std[self.varying], False)
            return (*frame, sh, sc), f
        v, st = self.varying, self.static
        per = self.families['inputs'][0]
        sh, sc, fv, _, _ = self.read('inputs', g * per + np.asarray(slots), g, None, mean[v],
                                     std[v], False)
        B, P = sh.shape[:2]
        C = len(v) + len(st)
        shift, scale = np.zeros((B, P, C), np.float32), np.zeros((B, P, C), np.float32)
        f = np.zeros((B, P, C, fv.shape[-1]), fv.dtype)
        shift[:, :, v], scale[:, :, v], f[:, :, v] = sh, sc, fv
        sh, sc, fs, _, _ = self.read('static', g, g, None, mean[st], std[st], False)
        shift[:, :, st], scale[:, :, st], f[:, :, st] = sh, sc, fs.astype(f.dtype)
        return (*frame, shift, scale), f

    def targets(self, g, stats: dict, evolving=None, slots_inp=None, slots_out=None):
        """The normalized latent targets (s, f, (w_emb, w_st)) of the geometry rows g: the
        outputs of a task without time; the output snapshot's evolving channels (`output`
        marching); or the pair (slot_inp, slot_out) (`residual` and `derivative` marching)."""
        mean, std = np.asarray(stats['mean_out']), np.asarray(stats['std_out'])
        frame, _ = self.layout(g)
        if 'outputs' in self.families:
            sh, sc, f, we, ws = self.read('outputs', g, g, None, mean, std, True)
        elif 'pairs' in self.families:
            per = self.families['pairs'][0]
            ordinal = np.asarray([self.ordinal[(int(a), int(b) - int(a))]
                                  for a, b in zip(slots_inp, slots_out)])
            sh, sc, f, we, ws = self.read('pairs', g * per + ordinal, g, None, mean, std, True)
        else:
            per = self.families['inputs'][0]
            channels = [self.varying.index(c) for c in evolving]
            sh, sc, f, we, ws = self.read('inputs', g * per + np.asarray(slots_out), g, channels,
                                          mean, std, True)
        return (*frame, sh, sc), f, (we, ws)


def widen(tree):
    """The tree with its float16 arrays (the cached embeddings) cast to float32, on the devices
    (inside a jitted step)."""
    return jax.tree.map(
        lambda a: a.astype(jnp.float32) if (getattr(a, 'dtype', None) == jnp.float16) else a, tree)


def restrict_assignments(a: np.ndarray, points: np.ndarray, partitions: int,
                         size: int | None = None) -> np.ndarray:
    """The assignments [B, E', 2] of the points `points` [B, K] of every function (in that
    order: point k of the result is point points[b, k]) among its assignments `a` [B, E, 2],
    padded to `size` edges (None: the most any function keeps) by edges from one extra point,
    index K, to the last partition, so they stay sorted by partition. The caller appends the
    extra point, with missing (NaN) values, so it is scored nowhere."""
    B, K = points.shape
    kept = []
    for a_b, p_b in zip(a, points):
        new = np.full(a_b[:, 0].max() + 1, -1, np.int64)
        new[p_b] = np.arange(K)
        src = new[a_b[:, 0]]
        keep = src >= 0
        kept.append(np.stack([src[keep], a_b[keep, 1]], -1).astype(a.dtype))
    E = max(len(k) for k in kept) if (size is None) else size
    assert all(len(k) <= E for k in kept), f'{max(len(k) for k in kept)} edges do not fit in {E}'
    pad = np.array([[K, partitions - 1]], a.dtype)
    return np.stack([np.concatenate([k, np.tile(pad, (E - len(k), 1))]) for k in kept])


def subset_points(sample_keys, n: int, size: int | None) -> np.ndarray | None:
    """A fixed random subset [B, size] of the n points of every sample, keyed by the sample (the
    same at every call), or None to keep all of them."""
    if (size is None) or (size >= n):
        return None
    return np.stack([np.sort(np.random.default_rng([7, int(k)]).permutation(n)[:size])
                     for k in sample_keys])


if __name__ == '__main__':
    from daedalus.downstream.data import make_dataset
    from daedalus.downstream.operator import load_backbone

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', required=True, help='the training config (a JSON file)')
    parser.add_argument('--workers', type=int, default=None,
                        help='the reader processes (default: the CPUs)')
    args = parser.parse_args()
    with open(args.config) as f:
        configs = json.load(f)
    assert settings(configs) is not None, 'the config has no cache block'
    datasets = {s: make_dataset(configs['data'], s) for s in ('train', 'validation')}
    ensure(configs, datasets, load_backbone(configs), args.workers,
           log=lambda m: print(m, flush=True))
