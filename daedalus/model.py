"""The autoencoder: partition a point cloud, encode every partition into a code, and decode the
codes at any points.

Shapes: B functions, N points, D spatial dimensions, C channels, P partitions, E assignment edges
(the (point, partition) pairs), d_zeta the latent dimension. The code of a batch of functions is
the pair (s, f):

    s: the static features (xshift [B, P, D], xscale [B, P, D], ushift [B, P, C], uscale [B, P, C]):
       the coordinate frame of every partition (its centre and per-axis extent) and the value frame
       of every partition and channel (the midrange of the values and the log of their half-range);
    f: [B, P, C, d_zeta] the embeddings, RMS-normalized (L2 norm sqrt(d_zeta)), and zero for a
       partition without any point.

The encoder and the decoder see every partition in its own normalized frame, the coordinates in
[-1, 1]^D and the values in [-1, 1], so the embedding carries the shape of the function alone and
the static features carry where it lies and how large it is.

Large clouds can be encoded and decoded in CHUNKS (`chunks` > 1 in `Autoencoder.encode`): the
points of every cloud are cut into `chunks` equal runs along a Morton curve, and every run is
partitioned into `partitions / chunks` partitions and encoded on its own, one run at a time, so
the memory of the partitioning and of the encoder is that of one run. The code is the same pair
(s, f) over all the partitions, chunk c's at [c P / chunks, (c + 1) P / chunks). The encoding
keeps only the clustering of every chunk (the `Chunks` layout); the decoding cuts the chunks
again and assigns every chunk's points again, one chunk at a time, so the assignments of all the
points are never held.
"""

import json
import math
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from daedalus.nn import (
    FeedForward,
    orthogonal_update,
    rms_norm,
    segment_density_weights,
    segment_mean,
    segment_weighted_mean,
)
from daedalus.partition import AGGREGATIONS, LLOYD_MODES, assign, cluster, morton_codes, partition

#: The directory of the checkpoints shipped with the package
CHECKPOINTS = Path(__file__).parent / 'checkpoints'
# Floor of the per-partition scales
PNORM_SCALE_FLOOR = 1e-08
# Lattice of the density-weighted aggregation per spatial dimension: GRID^D nodes over the
# normalized box of every partition
DENSITY_GRID = {2: 17, 3: 11}
# Bits per axis of the Morton curve that cuts a cloud into chunks, per spatial dimension ((2^bits)^D
# cells must fit an int32; points sharing a cell are ordered by their index)
CHUNK_CURVE_BITS = {2: 15, 3: 10}


def by_device(fn, *batched):
    """Apply `fn` to a batch in one group of functions per device, under `jax.vmap`.

    The encoder and the decoder flatten their batch into one long axis and index it with
    data-dependent indices, which hides from the compiler that a function only touches its own
    block: with the batch split over several devices, every gather and scatter would be
    partitioned as a full-size buffer on each device and an all-reduce. With one group per device
    (the largest divisor of the batch up to the number of devices), the group axis is the axis the
    batch is split along, and each device flattens only its own functions. On one device, `fn`
    simply runs on the whole batch.
    """
    B = jax.tree.leaves(batched)[0].shape[0]
    G = math.gcd(B, jax.device_count())
    if G == 1:
        return fn(*batched)
    grouped = jax.tree.map(lambda a: a.reshape(G, B // G, *a.shape[1:]), batched)
    out = jax.vmap(fn)(*grouped)
    return jax.tree.map(lambda a: a.reshape(B, *a.shape[2:]), out)


def pad_coordinates(x: jax.Array, dim: int) -> jax.Array:
    """Embed coordinates [..., d], d <= dim, in `dim` dimensions by padding them with zeros: a 2D
    cloud lies on the plane z = 0 of a 3D model."""
    d = x.shape[-1]
    assert d <= dim, f'coordinates of {d} dimensions given to a model of {dim}'
    if d == dim:
        return x
    return jnp.concatenate([x, jnp.zeros(x.shape[:-1] + (dim - d,), x.dtype)], axis=-1)


def flatten(assignments, *arrays, n_src: int, n_dst: int):
    """Merge the batch axis into the node axis.

    The assignments [B, E, 2] become the source and destination indices [B E], every function's
    indices shifted by its offset, and every array [B, n, ...] becomes [B n, ...].
    """
    B = assignments.shape[0]
    idx_src = (assignments[..., 0] + (jnp.arange(B) * n_src)[:, None]).reshape(-1)
    idx_dst = (assignments[..., 1] + (jnp.arange(B) * n_dst)[:, None]).reshape(-1)
    return idx_src, idx_dst, *[a.reshape(a.shape[0] * a.shape[1], -1) for a in arrays]


def apply_units(units, unit_reps: int, block_reps: int, carry, apply, checkpointing: bool = False):
    """Run `apply(unit, carry) -> carry` through `block_reps` blocks, a block being every distinct
    unit in turn, each applied `unit_reps` times in a row. The units are stacked and run under one
    scan, so that the body of a unit compiles once. With `checkpointing`, every unit application is
    rematerialized: the backward pass keeps only its input and recomputes its activations."""
    dynamic = [eqx.filter(unit, eqx.is_array) for unit in units]
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *dynamic)
    static = eqx.filter(units[0], eqx.is_array, inverse=True)

    def step(carry, s):
        i = (s // unit_reps) % len(units)
        unit = eqx.combine(jax.tree.map(lambda leaf: leaf[i], stacked), static)
        return apply(unit, carry), None

    if checkpointing:
        step = jax.checkpoint(step)
    steps = jnp.arange(len(units) * unit_reps * block_reps)
    return jax.lax.scan(step, carry, steps)[0]


class EncoderUnit(eqx.Module):
    """One refinement of the embeddings of the partitions by the points they hold."""

    # NOTE: `sorted` is a leaf of the serialized checkpoints
    sorted: bool
    ff: FeedForward

    def __init__(self, latent_dim: int, hidden_dim: int, num_hidden_layers: int,
                 mixed_precision: bool, *, rngkey):
        self.sorted = True
        self.ff = FeedForward(
            2 * latent_dim, [hidden_dim] * (num_hidden_layers + 1) + [latent_dim],
            mixed_precision=mixed_precision, rngkey=rngkey)

    def __call__(self, f_pnodes_edg, f_snodes, idx_dst, weights, scale):
        """Refine the embeddings f_snodes [P, d]: an update per edge from the lifted point
        f_pnodes_edg [E, d] and its partition's embedding, aggregated into the partition by the
        density weights, folded in by an orthogonal update of strength `scale`, and
        re-normalized."""
        g = jax.vmap(self.ff)(f_pnodes_edg, f_snodes[idx_dst])
        g = segment_weighted_mean(
            g, idx_dst, weights, num_segments=f_snodes.shape[0], indices_are_sorted=True)
        return rms_norm(orthogonal_update(f_snodes, g, scale))


class Encoder(eqx.Module):
    """Encode every partition of a function from its normalized points.

    The points of a partition are normalized (PartNorm): the coordinates are shifted by the centre
    of the partition and scaled by its per-axis extent, and the values are min-max normalized to
    [-1, 1]. Every point is then lifted to an embedding, the embeddings are averaged into the
    partition with density weights (so that the result does not depend on the sampling), and the
    partition's embedding is refined `block_reps` times by the units.
    """

    # NOTE: The field order is the order of the leaves of the serialized checkpoints
    latent_dim: int
    dim: int = eqx.field(static=True)
    num_hidden_layers: int
    ff_pnodes: FeedForward
    ff_snodes: FeedForward
    units: tuple
    log_correction_scale: jax.Array
    unit_reps: int = eqx.field(static=True)
    block_reps: int = eqx.field(static=True)
    #: Gradient checkpointing of the units (see `apply_units`); changes no weight and no result
    checkpointing: bool = eqx.field(static=True, default=False)

    def __init__(self, latent_dim: int, dim: int, hidden_layers: int, hidden_dim: int,
                 units: int, unit_reps: int, block_reps: int, mixed_precision: bool,
                 checkpointing: bool = False, *, rngkey):
        keys = jax.random.split(rngkey, units + 2)
        self.latent_dim = latent_dim
        self.dim = dim
        self.num_hidden_layers = hidden_layers
        self.unit_reps = unit_reps
        self.block_reps = block_reps
        self.checkpointing = checkpointing
        self.ff_pnodes = FeedForward(
            dim + 1, [latent_dim, latent_dim], postnorm=True, mixed_precision=mixed_precision,
            rngkey=keys[0])
        self.ff_snodes = FeedForward(
            latent_dim, [latent_dim, latent_dim], postnorm=True, norm_use_weight=False,
            mixed_precision=mixed_precision, rngkey=keys[1])
        self.units = tuple(
            EncoderUnit(latent_dim, hidden_dim, hidden_layers, mixed_precision, rngkey=k)
            for k in keys[2:])
        self.log_correction_scale = jnp.array(-2.3)

    def encode(self, x_pnodes, u_pnodes, x_snodes, assignments):
        """Encode one channel.

        Args:
            x_pnodes: [B, N, D] the points.
            u_pnodes: [B, N, 1] the values of the channel.
            x_snodes: [B, P, D] the centres of the partitions.
            assignments: [B, E, 2] the (point, partition) pairs, sorted by partition.

        Returns:
            The static features (xshift, xscale, ushift, uscale), each [B, P, *], and the
            embeddings [B, P, d_zeta].
        """
        B, N, P = x_pnodes.shape[0], x_pnodes.shape[1], x_snodes.shape[1]
        src, dst, x_flt, u_flt, xs_flt = flatten(
            assignments, x_pnodes, u_pnodes, x_snodes, n_src=N, n_dst=P)
        x_edg, u_edg = x_flt[src], u_flt[src]
        segments = dict(num_segments=B * P, indices_are_sorted=True)

        # NOTE: A NaN value marks a point where the function has no value: the point keeps its
        # place in the geometry, but sets no value frame and weighs zero; a partition without any
        # value gets the zero embedding and the zero value frame
        valid = jnp.isfinite(u_edg[:, 0])
        u_edg = jnp.where(valid[:, None], u_edg, 0.0)
        nonempty = jax.ops.segment_max(valid, dst, **segments)

        # The coordinates: shifted by the centre and scaled by the per-axis extent
        x_edg = x_edg - xs_flt[dst]
        xscale = jax.ops.segment_max(jnp.abs(x_edg), dst, **segments)
        xscale = jnp.where((xscale < PNORM_SCALE_FLOOR), 1.0, xscale)
        x_edg = x_edg / xscale[dst]
        weights = segment_density_weights(
            x_edg, dst, num_segments=(B * P), grid=DENSITY_GRID[self.dim], valid=valid)

        # The values: min-max normalized
        # NOTE: An empty partition has a NaN shift and gets the zero shift; a constant one keeps
        # its shift and has its scale raised to the floor, so that it decodes to its constant
        u_min = jax.ops.segment_min(jnp.where(valid[:, None], u_edg, +jnp.inf), dst, **segments)
        u_max = jax.ops.segment_max(jnp.where(valid[:, None], u_edg, -jnp.inf), dst, **segments)
        ushift, uscale = (u_max + u_min) / 2, (u_max - u_min) / 2
        finite = jnp.isfinite(ushift)
        ushift = jnp.where(finite, ushift, 0.0)
        uscale = jnp.where(finite, jnp.maximum(uscale, PNORM_SCALE_FLOOR), 1.0)
        u_edg = jnp.clip((u_edg - ushift[dst]) / uscale[dst], -1.0, 1.0)
        u_edg = jnp.where(valid[:, None], u_edg, 0.0)

        # Lift every point, aggregate into its partition, and refine
        f_edg = jax.vmap(self.ff_pnodes)(x_edg, u_edg)
        f = segment_weighted_mean(f_edg, dst, weights, **segments)
        f = jax.vmap(self.ff_snodes)(f)
        scale = jnp.exp(self.log_correction_scale)
        f = apply_units(
            self.units, self.unit_reps, self.block_reps, f,
            lambda unit, f: unit(f_edg, f, dst, weights, scale), self.checkpointing)

        f = jnp.where(nonempty[:, None], f, 0.0).reshape(B, P, -1)
        # NOTE: The scale is stored as its logarithm
        s = (x_snodes, xscale.reshape(B, P, -1), ushift.reshape(B, P, -1),
             jnp.log(uscale).reshape(B, P, -1))
        return s, f

    def __call__(self, x_pnodes, u_pnodes, x_snodes, assignments):
        """Encode every channel of the functions u_pnodes [B, N, C] on the points x_pnodes
        [B, N, D], on their own, into the partitions with centres x_snodes [B, P, D] and the
        assignments [B, E, 2] -> (s, f), the code of the module docstring."""
        return by_device(self._encode_batch, x_pnodes, u_pnodes, x_snodes, assignments)

    def _encode_batch(self, x_pnodes, u_pnodes, x_snodes, assignments):
        x_pnodes = pad_coordinates(x_pnodes, self.dim)
        x_snodes = pad_coordinates(x_snodes, self.dim)
        B, N, C = u_pnodes.shape

        def tile(a):
            return jnp.repeat(a, C, axis=0)

        u = u_pnodes.transpose(0, 2, 1).reshape(B * C, N, 1)
        (_, xscale, ushift, uscale), f = self.encode(
            tile(x_pnodes), u, tile(x_snodes), tile(assignments))
        P = f.shape[1]

        def unfold(a):
            return a.reshape(B, C, P, -1).transpose(0, 2, 1, 3)

        s = (x_snodes, xscale.reshape(B, C, P, -1)[:, 0], unfold(ushift)[..., 0],
             unfold(uscale)[..., 0])
        return s, unfold(f)


class DecoderUnit(eqx.Module):
    """One residual update of the lifted points by the embedding of their partition."""

    # NOTE: `scale_residual` is a leaf of the serialized checkpoints
    scale_residual: float
    ff_merge: FeedForward

    def __init__(self, latent_dim: int, hidden_dim: int, num_hidden_layers: int,
                 scale_residual: float, mixed_precision: bool, *, rngkey):
        self.scale_residual = scale_residual
        self.ff_merge = FeedForward(
            latent_dim + hidden_dim, [hidden_dim] * (num_hidden_layers + 1), prenorm=True,
            postnorm=True, mixed_precision=mixed_precision, rngkey=rngkey)

    def __call__(self, f_snodes_edg, h):
        return h + self.scale_residual * jax.vmap(self.ff_merge)(f_snodes_edg, h)


class Decoder(eqx.Module):
    """Decode a point from every partition it is assigned to.

    The point's coordinate is normalized in the frame of the partition, lifted, merged with the
    partition's embedding by the units, read out, and un-normalized by the partition's value frame.
    The decodes of a point from its partitions are combined by a partition-of-unity average with
    Gaussian weights exp(-|x~|^2 / 2 sigma^2) of its normalized coordinate x~ (`pou_sigma`), or by
    the plain mean (`pou_sigma` None). A decode reads only the point's own coordinate, so a code
    decodes at any points.
    """

    # NOTE: The field order is the order of the leaves of the serialized checkpoints
    latent_dim: int
    dim: int = eqx.field(static=True)
    num_hidden_layers: int
    hidden_dim: int
    ff_up: FeedForward
    ff_down: FeedForward
    units: tuple
    unit_reps: int = eqx.field(static=True)
    block_reps: int = eqx.field(static=True)
    pou_sigma: float | None = eqx.field(static=True)
    #: Gradient checkpointing of the units (see `apply_units`); changes no weight and no result
    checkpointing: bool = eqx.field(static=True, default=False)

    def __init__(self, latent_dim: int, dim: int, hidden_layers: int, hidden_dim: int,
                 units: int, unit_reps: int, block_reps: int, mixed_precision: bool,
                 pou_sigma: float | None, checkpointing: bool = False, *, rngkey):
        keys = jax.random.split(rngkey, units + 2)
        self.latent_dim = latent_dim
        self.dim = dim
        self.num_hidden_layers = hidden_layers
        self.hidden_dim = hidden_dim
        self.unit_reps = unit_reps
        self.block_reps = block_reps
        self.pou_sigma = pou_sigma
        self.checkpointing = checkpointing
        depth = units * unit_reps * block_reps
        self.ff_up = FeedForward(
            dim, [hidden_dim, hidden_dim], postnorm=True, mixed_precision=mixed_precision,
            rngkey=keys[0])
        self.units = tuple(
            DecoderUnit(latent_dim, hidden_dim, hidden_layers, 1.0 / depth ** 0.5,
                        mixed_precision, rngkey=k)
            for k in keys[2:])
        self.ff_down = FeedForward(
            hidden_dim, [hidden_dim, 1], prenorm=True, mixed_precision=mixed_precision,
            rngkey=keys[1])

    def decode(self, s_snodes, f_snodes, x_pnodes, assignments):
        """Decode one channel.

        Args:
            s_snodes: the static features (xshift [B, P, D], xscale [B, P, D], ushift [B, P, 1],
                uscale [B, P, 1]).
            f_snodes: [B, P, d_zeta] the embeddings.
            x_pnodes: [B, N, D] the points to decode at.
            assignments: [B, E, 2] the (point, partition) pairs of the points.

        Returns:
            [B, N, 1] the values at the points.
        """
        B, N, P = x_pnodes.shape[0], x_pnodes.shape[1], f_snodes.shape[1]
        src, dst, x_flt, f_flt, xshift, xscale, ushift, uscale = flatten(
            assignments, x_pnodes, f_snodes, *s_snodes, n_src=N, n_dst=P)
        x_edg = (x_flt[src] - xshift[dst]) / xscale[dst]
        f_edg = f_flt[dst]

        h = jax.vmap(self.ff_up)(x_edg)
        h = apply_units(
            self.units, self.unit_reps, self.block_reps, h, lambda unit, h: unit(f_edg, h),
            self.checkpointing)
        u_edg = jax.vmap(self.ff_down)(h)
        u_edg = u_edg * jnp.exp(uscale[dst]) + ushift[dst]

        if self.pou_sigma is None:
            u = segment_mean(u_edg, src, num_segments=(B * N))
        else:
            # NOTE: The weights are taken in log space, shifted by every point's largest, so that
            # none underflows
            logw = -0.5 * jnp.sum(jnp.square(x_edg.astype(jnp.float32)), axis=-1)
            logw = logw / self.pou_sigma ** 2
            logw = logw - jax.ops.segment_max(logw, src, num_segments=(B * N))[src]
            u = segment_weighted_mean(u_edg, src, jnp.exp(logw), num_segments=(B * N))
        return u.reshape(B, N, -1)

    def __call__(self, s_snodes, f_snodes, x_pnodes, assignments):
        """Decode every channel of the code (s_snodes, f_snodes [B, P, C, d_zeta]) at the points
        x_pnodes [B, N, D] with their assignments [B, E, 2] -> [B, N, C]."""
        return by_device(self._decode_batch, s_snodes, f_snodes, x_pnodes, assignments)

    def _decode_batch(self, s_snodes, f_snodes, x_pnodes, assignments):
        x_pnodes = pad_coordinates(x_pnodes, self.dim)
        xshift, xscale, ushift, uscale = s_snodes
        B, P, C = ushift.shape

        def tile(a):
            return jnp.repeat(a, C, axis=0)

        def fold(a):
            return a.transpose(0, 2, 1, *range(3, a.ndim)).reshape(B * C, P, -1)

        s = (tile(xshift), tile(xscale), fold(ushift[..., None]), fold(uscale[..., None]))
        u = self.decode(s, fold(f_snodes), tile(x_pnodes), tile(assignments))
        return u.reshape(B, C, -1).transpose(0, 2, 1)


class Chunks(NamedTuple):
    """The layout of a chunked encoding, which its decoding reads: the clustering of every chunk,
    from which the decoding assigns the chunk's points again, one chunk at a time, so that the
    assignments of all the points never exist at once (for a huge cloud, they would be the largest
    array of all).

    centers: [B, chunks, n, D] the fitted centres of the partitions of every chunk.
    table: [B, chunks, n, W] the neighbour table of those centres.
    """

    centers: jax.Array
    table: jax.Array


def chunk_ids(x, chunks: int) -> jax.Array:
    """[B, N] the chunk of every point of the clouds x [B, N, D]: the points cut into `chunks` runs
    of exactly N / chunks along a Morton curve over the bounding box of every cloud, the runs a
    stable sort of the codes would give (ties by index), without sorting.

    The cut needs only the keys (code, index) at the boundary ranks N / chunks, 2 N / chunks, ...:
    a histogram of the high half of the code's bits gives the bin of every boundary, a histogram of
    the low half of that bin's codes the boundary's code, and the points of that code are split by
    their index. A point's chunk is then the number of boundary keys its own key is at or past.
    Integer arithmetic only, so the encoding and the decoding, which both compute it, cut the same
    chunks.
    """
    B, N, D = x.shape
    assert N % chunks == 0, f'{N} points do not split into {chunks} equal chunks'
    assert chunks <= 32767, f'{chunks} chunks'
    bits = CHUNK_CURVE_BITS[D]
    # The code's D * bits bits, cut into a high part of hb bits and a low one of lb
    lb = D * bits // 2
    hb = D * bits - lb
    dtype = jnp.int8 if chunks <= 127 else jnp.int16

    def one(x):
        lo, hi = jnp.min(x, axis=0), jnp.max(x, axis=0)
        q = jnp.floor((x - lo) / (hi - lo + 1e-9) * (2 ** bits - 1))
        code = morton_codes(jnp.clip(q, 0, 2 ** bits - 1).astype(jnp.int32), bits)
        high, low = code >> lb, code & (2 ** lb - 1)
        ranks = (N // chunks) * jnp.arange(1, chunks, dtype=jnp.int32)
        # Histogram 1: the bin (high bits) of every boundary rank, and the points before that bin
        cum = jnp.cumsum(jax.ops.segment_sum(jnp.ones(N, jnp.int32), high, num_segments=2 ** hb))
        h = jnp.searchsorted(cum, ranks, side='right').astype(jnp.int32)
        before = jnp.where(h > 0, cum[jnp.maximum(h - 1, 0)], 0)

        # Histogram 2, over the low bits of that bin's points: the boundary code t and the k
        # points of code t before it
        def boundary(args):
            h, rank, before = args
            cum = jnp.cumsum(jax.ops.segment_sum(
                (high == h).astype(jnp.int32), low, num_segments=2 ** lb))
            l = jnp.searchsorted(cum, rank - before, side='right').astype(jnp.int32)  # noqa: E741
            k = rank - before - jnp.where(l > 0, cum[jnp.maximum(l - 1, 0)], 0)
            return (h << lb) | l, k

        t, k = jax.lax.map(boundary, (h, ranks, before))

        # A point's chunk: the boundaries its key is at or past, by its code or, at a boundary's
        # code, by its index
        def add(ids, boundary):
            t, k = boundary
            tied = code == t
            past = (code > t) | (tied & (jnp.cumsum(tied, dtype=jnp.int32) - 1 >= k))
            return ids + past.astype(dtype), None

        return jax.lax.scan(add, jnp.zeros(N, dtype), (t, k))[0]

    return jax.vmap(one)(x)


def chunk_points(ids, c, size: int) -> jax.Array:
    """[B, size] the indices of the points of chunk c (in index order), from `chunk_ids`."""
    return jax.vmap(lambda ids: jnp.nonzero(ids == c, size=size)[0])(ids)


class Autoencoder(eqx.Module):
    """The partitioner, the encoder and the decoder.

    The partitioner settings are static fields: set them when loading,
    `load('med', aggregation='mean')`, or replace them on a loaded model,
    `dataclasses.replace(model, aggregation='mean')`.
    """

    encoder: Encoder
    decoder: Decoder
    #: The number of Lloyd iterations of the partitioner
    iterations: int = eqx.field(static=True)
    #: The number of assignments per point (1.0: one partition per point; above it, the
    #: partitions overlap)
    overlap: float = eqx.field(static=True)
    #: The centres of the partitioner: 'midrange' (k-mids) or 'mean' (k-means)
    aggregation: str = eqx.field(static=True, default='midrange')
    #: The partitioner fits its clustering on a random 1 / `subsample` of the points (1: all)
    subsample: float = eqx.field(static=True, default=1)
    #: The assignment of the Lloyd iterations: 'local', or 'first_exact' (the first one among all
    #: the centres, for irregular geometries)
    lloyd: str = eqx.field(static=True, default='local')

    def partition(self, x, partitions: int, rngkey=None):
        """Partition the clouds x [B, N, D] into `partitions` each.

        Returns:
            centers: [B, P, D] the centres of the partitions.
            assignments: [B, E, 2] the (point, partition) pairs, sorted by partition.
        """
        x = pad_coordinates(x, self.encoder.dim)
        rngkey = jax.random.PRNGKey(0) if (rngkey is None) else rngkey
        keys = jax.random.split(rngkey, x.shape[0])

        def one(key, x):
            return partition(key, x, partitions, self.iterations, self.overlap, self.aggregation,
                             self.subsample, self.lloyd)

        return jax.vmap(one)(keys, x)

    def encode(self, x, u, partitions: int, rngkey=None, chunks: int = 1):
        """Partition and encode the functions u [B, N, C] on the clouds x [B, N, D].

        Args:
            x: [B, N, D] the coordinates.
            u: [B, N, C] the values (NaN: missing).
            partitions: The number of partitions of every function.
            rngkey: The key of the partitions (a fixed key if None).
            chunks: The number of chunks to encode one after the other (see the module
                docstring); N and `partitions` must be divisible by it. 1 encodes every cloud
                whole.

        Returns:
            assignments: [B, E, 2] the (point, partition) pairs, sorted by partition, or with
                `chunks` > 1 the `Chunks` layout.
            s, f: the code of the module docstring; the centres of the partitions are s[0].
        """
        if chunks == 1:
            centers, assignments = self.partition(x, partitions, rngkey)
            s, f = self.encoder(x, u, centers, assignments)
            return assignments, s, f
        assert partitions % chunks == 0, (
            f'{partitions} partitions do not split into {chunks} equal chunks')
        x = pad_coordinates(x, self.encoder.dim)
        n, S = partitions // chunks, x.shape[1] // chunks
        B = x.shape[0]
        ids = chunk_ids(x, chunks)
        rngkey = jax.random.PRNGKey(0) if (rngkey is None) else rngkey
        keys = jax.random.split(rngkey, chunks)

        def step(inputs):
            c, key = inputs
            idx = chunk_points(ids, c, S)[..., None]
            x_c, u_c = jnp.take_along_axis(x, idx, axis=1), jnp.take_along_axis(u, idx, axis=1)
            clusters = self._cluster_chunk(x_c, n, key)
            centers, assignments = self._assign_chunk(x_c, clusters, n)
            s, f = self.encoder(x_c, u_c, centers, assignments)
            return s, f, clusters

        # NOTE: `lax.map` runs the chunks one after the other, so that the memory is one chunk's
        s, f, (centers_fit, table) = jax.lax.map(step, (jnp.arange(chunks), keys))

        def merge(a):  # [chunks, B, n, ...] -> [B, chunks * n, ...]
            return jnp.swapaxes(a, 0, 1).reshape(B, chunks * n, *a.shape[3:])

        layout = Chunks(centers=jnp.swapaxes(centers_fit, 0, 1), table=jnp.swapaxes(table, 0, 1))
        return layout, jax.tree.map(merge, s), merge(f)

    def _cluster_chunk(self, x, n: int, rngkey):
        """The clusterings (centres [B, n, D], neighbour tables [B, n, W]) of the points x
        [B, S, D] of one chunk, one key per function split from `rngkey`."""
        keys = jax.random.split(rngkey, x.shape[0])
        centers, _, table = jax.vmap(
            lambda key, x: cluster(key, x, n, self.iterations, self.aggregation,
                                   self.subsample, self.lloyd))(keys, x)
        return centers, table

    def _assign_chunk(self, x, clusters, n: int):
        """The (centres, assignments) of the points x [B, S, D] of one chunk to its clusterings,
        from the curve guess (without the labels of the fit), so that the encoding and the
        decoding of a chunk assign its points identically."""
        return jax.vmap(lambda x, centers, table: assign(
            x, centers, table, None, n, self.overlap, self.aggregation))(x, *clusters)

    def chunk(self, x, ids, layout: Chunks, c):
        """The points of chunk c of the clouds x [B, N, D] (padded) in a chunked encoding: their
        indices [B, S], coordinates [B, S, D] and assignments [B, E_c, 2] (local to the chunk),
        from the chunk cut `ids` (`chunk_ids`) and the chunks' clusterings."""
        chunks, n = layout.centers.shape[1:3]
        idx = chunk_points(ids, c, x.shape[1] // chunks)
        x_c = jnp.take_along_axis(x, idx[..., None], axis=1)
        clusters = (layout.centers[:, c], layout.table[:, c])
        return idx, x_c, self._assign_chunk(x_c, clusters, n)[1]

    def decode(self, s, f, x, assignments):
        """Decode the code (s, f) at the points x [B, N, D] with their assignments -> [B, N, C].

        `assignments` are the assignments that `encode` returned, or its `Chunks` layout, which
        decodes chunk by chunk: every chunk's points are cut again and assigned again to the
        chunk's clustering, which gives the assignments of the encoding exactly, and every chunk
        writes its values into the output in place, so that only the output and one chunk are
        held.
        """
        if not isinstance(assignments, Chunks):
            return self.decoder(s, f, x, assignments)
        layout = assignments
        x = pad_coordinates(x, self.encoder.dim)
        B, chunks, n = layout.centers.shape[:3]
        ids = chunk_ids(x, chunks)

        def step(out, c):
            idx, x_c, assignments = self.chunk(x, ids, layout, c)

            def part(a):
                return jax.lax.dynamic_slice_in_dim(a, c * n, n, axis=1)

            u_c = self.decoder(jax.tree.map(part, s), part(f), x_c, assignments)
            return out.at[jnp.arange(B)[:, None], idx].set(u_c.astype(out.dtype)), None

        # NOTE: Checkpointed, so that a gradient through the decoding (the physical loss) also holds
        # one chunk's activations at a time: its backward pass recomputes every chunk in turn,
        # rather than storing the activations of all of them
        out = jnp.zeros((B, x.shape[1], f.shape[2]), jnp.float32)
        return jax.lax.scan(jax.checkpoint(step), out, jnp.arange(chunks))[0]

    def __call__(self, x, u, partitions: int, rngkey=None, chunks: int = 1):
        """Reconstruct the functions u [B, N, C] on the clouds x [B, N, D] -> [B, N, C]."""
        assignments, s, f = self.encode(x, u, partitions, rngkey, chunks)
        return self.decode(s, f, x, assignments)


def load(checkpoint: str | Path, checkpointing: bool = False, **partitioner) -> Autoencoder:
    """Load an autoencoder from a checkpoint.

    Args:
        checkpoint: The name of a shipped checkpoint ('med' or 'sml'), or the path of a checkpoint
            directory holding `configs.json` (the architecture and the partitioner) and
            `model.eqx` (the weights).
        checkpointing: Gradient checkpointing of the units of the encoder and the decoder: a
            backward pass through them keeps only the input of every unit and recomputes its
            activations, which saves memory when differentiating through the decoder (the
            physical loss) or the encoder, at the cost of about one more forward pass. It changes
            no weight and no result.
        **partitioner: Overrides of the partitioner settings of the checkpoint: `aggregation`
            ('midrange' for k-mids, 'mean' for k-means), `iterations` (the number of Lloyd
            iterations), `overlap` (the number of assignments per point) and `subsample` (fit
            the clustering on a random 1 / `subsample` of the points, which cuts the cost of the
            partitioning of large clouds; every point is assigned all the same) and `lloyd`
            ('local', or 'first_exact': the first Lloyd iteration assigns every point among all
            the centres, which helps on thin or holed geometries at the cost of N P distances).

    Returns:
        The autoencoder.
    """
    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir() and (CHECKPOINTS / checkpoint).is_dir():
        checkpoint = CHECKPOINTS / checkpoint
    with open(checkpoint / 'configs.json') as f:
        configs = json.load(f)
    arch = configs['architecture']
    settings = configs['partitioner'] | {k: v for k, v in partitioner.items() if v is not None}
    settings = {'subsample': 1, 'lloyd': 'local'} | settings
    assert set(settings) == {'aggregation', 'iterations', 'overlap', 'subsample', 'lloyd'}, settings
    assert settings['aggregation'] in AGGREGATIONS, settings['aggregation']
    assert settings['lloyd'] in LLOYD_MODES, settings['lloyd']

    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    shared = dict(latent_dim=arch['latent_dimension'], dim=arch['dim'],
                  mixed_precision=arch['mixed_precision'])
    enc, dec = arch['encoder'], arch['decoder']
    template = Autoencoder(
        encoder=Encoder(
            **shared, hidden_layers=enc['hidden_layers'], hidden_dim=enc['hidden_dim'],
            units=enc['units'], unit_reps=enc['unit_reps'], block_reps=enc['block_reps'],
            checkpointing=checkpointing, rngkey=keys[0]),
        decoder=Decoder(
            **shared, hidden_layers=dec['hidden_layers'], hidden_dim=dec['hidden_dim'],
            units=dec['units'], unit_reps=dec['unit_reps'], block_reps=dec['block_reps'],
            pou_sigma=arch['pou_sigma'], checkpointing=checkpointing, rngkey=keys[1]),
        **settings,
    )
    with open(checkpoint / 'model.eqx', 'rb') as f:
        return eqx.tree_deserialise_leaves(f, template)
