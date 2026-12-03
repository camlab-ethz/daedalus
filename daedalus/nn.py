"""Layers and segment reductions shared by the encoder, the decoder and the processor.

A "segment" reduction aggregates the rows of an array into groups given by an index per row, as
`jax.ops.segment_sum` does. The models use them to aggregate the points of every partition (or the
partitions of every point) without padding the partitions to a common size.
"""

import itertools
import math
from typing import Sequence

import equinox as eqx
import jax
import jax.numpy as jnp

# Compute dtype of the matmuls under mixed precision. The stored weights, the norms and the
# reductions stay in float32.
MIXED_PRECISION_COMPUTE_DTYPE = jnp.bfloat16
# Epsilon of every RMS norm
RMS_EPS = 1e-05


def rms_norm(x: jax.Array) -> jax.Array:
    """The weight-free RMS norm along the last axis: the output has a root mean square of one,
    hence an L2 norm of sqrt(width)."""
    return x * jax.lax.rsqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + RMS_EPS)


class FeedForward(eqx.Module):
    """A multi-layer perceptron with GELU activations on every layer but the last.

    The inputs are concatenated along their last axis. An optional RMS norm is applied to the
    input (`prenorm`) and to the output (`postnorm`). Under mixed precision the matmuls run in
    bfloat16 while the stored weights stay in float32, and the output is cast back to the dtype of
    the input.

    Args:
        in_features: The width of the concatenated input.
        layer_sizes: The widths of the layers; the last one is the width of the output.
        prenorm: Whether to normalize the input.
        postnorm: Whether to normalize the output.
        norm_use_weight: Whether the norms have a learned scale.
        mixed_precision: Whether to run the matmuls in bfloat16.
        rngkey: The key of the initialization.
    """

    # NOTE: Every non-static field is a leaf of the serialized checkpoints, read in this order, so
    # the fields that are no longer used (the flags and the dropout) are kept for them to load
    layers: list
    use_prenorm: bool
    use_postnorm: bool
    use_condnorm: bool
    concatenate_axis: int
    dropout: float
    dropouts: list
    prenorm: eqx.nn.RMSNorm | None
    postnorm: eqx.nn.RMSNorm | None
    mixed_precision: bool = eqx.field(static=True)

    def __init__(
        self,
        in_features: int,
        layer_sizes: Sequence[int],
        *,
        prenorm: bool = False,
        postnorm: bool = False,
        norm_use_weight: bool = True,
        mixed_precision: bool = True,
        rngkey: jax.Array,
    ):
        keys = jax.random.split(rngkey, len(layer_sizes))
        features = [in_features] + list(layer_sizes)
        self.layers = [
            eqx.nn.Linear(features[i], features[i + 1], key=keys[i])
            for i in range(len(layer_sizes))
        ]
        self.use_prenorm = prenorm
        self.use_postnorm = postnorm
        self.use_condnorm = False
        self.concatenate_axis = -1
        self.dropout = 0.0
        self.dropouts = [eqx.nn.Dropout(0.0) for _ in range(len(layer_sizes) - 1)]
        self.prenorm = (
            eqx.nn.RMSNorm(in_features, use_weight=norm_use_weight, use_bias=False)
            if prenorm else None
        )
        self.postnorm = (
            eqx.nn.RMSNorm(layer_sizes[-1], use_weight=norm_use_weight, use_bias=False)
            if postnorm else None
        )
        self.mixed_precision = mixed_precision

    def __call__(self, *args: jax.Array) -> jax.Array:
        """Apply the network to one input vector (vmap it over a batch); the arguments are
        concatenated into the input."""
        x = jnp.concatenate(args, axis=-1)
        if self.prenorm is not None:
            x = self.prenorm(x)
        dtype = x.dtype
        if self.mixed_precision:
            x = x.astype(MIXED_PRECISION_COMPUTE_DTYPE)
        for i, layer in enumerate(self.layers):
            # NOTE: Under mixed precision the weights are cast to the dtype of the input, so that
            # the matmul runs in bfloat16
            if self.mixed_precision:
                layer = jax.tree.map(
                    lambda a: a.astype(x.dtype) if eqx.is_inexact_array(a) else a, layer)
            x = layer(x)
            if i < len(self.layers) - 1:
                x = jax.nn.gelu(x)
        x = x.astype(dtype)
        if self.postnorm is not None:
            x = self.postnorm(x)
        return x


def orthogonal_update(h: jax.Array, g: jax.Array, scale: jax.Array) -> jax.Array:
    """Add to `h` the part of RMSNorm(g) that is orthogonal to `h`, with strength `scale`.

    `h` must be RMS-normalized (so that h . h is its width). Removing the part of the update that
    is parallel to `h` keeps the update from only rescaling `h`, which a following norm would undo,
    and normalizing it first makes `scale` the only control of the size of the step.
    """
    g = rms_norm(g)
    g_ort = g - (jnp.sum(g * h, axis=-1, keepdims=True) / h.shape[-1]) * h
    return h + scale * g_ort


def segment_mean(arr: jax.Array, idx: jax.Array, num_segments: int) -> jax.Array:
    """The mean of the rows of `arr` in every segment `idx`; zero for an empty segment."""
    sums = jax.ops.segment_sum(arr, idx, num_segments=num_segments)
    counts = jax.ops.segment_sum(jnp.ones_like(arr), idx, num_segments=num_segments)
    return sums / jnp.maximum(counts, 1.0)


def segment_weighted_mean(
    arr: jax.Array,
    idx: jax.Array,
    weights: jax.Array,
    num_segments: int,
    indices_are_sorted: bool = False,
) -> jax.Array:
    """The mean of the rows of `arr` in every segment `idx`, every row weighted by `weights`
    [n_rows]; zero for an empty segment."""
    w = weights.reshape((-1,) + (1,) * (arr.ndim - 1)).astype(arr.dtype)
    sums = jax.ops.segment_sum(
        arr * w, idx, num_segments=num_segments, indices_are_sorted=indices_are_sorted)
    totals = jax.ops.segment_sum(
        jnp.broadcast_to(w, arr.shape), idx, num_segments=num_segments,
        indices_are_sorted=indices_are_sorted)
    return sums / jnp.maximum(totals, jnp.finfo(arr.dtype).tiny)


def segment_density_weights(
    x: jax.Array, idx: jax.Array, num_segments: int, grid: int, valid: jax.Array
) -> jax.Array:
    """The inverse of a density estimate of the points within every segment, as weights [n].

    `x` [n, D] are the coordinates of the points in the normalized box [-1, 1]^D of their segment
    `idx` [n]. Every valid point deposits a unit mass on the 2^D nodes of a `grid`^D lattice over
    the box with multilinear (cloud-in-cell) weights, and its density is the lattice read back at
    it. A repeated or clustered point thus weighs about as much as one point, so that the
    aggregation of a partition does not depend on how densely it is sampled. The weight of an
    invalid point (`valid` False) is zero.
    """
    D = x.shape[-1]
    g = (jnp.clip(x, -1.0, 1.0) + 1.0) / 2.0 * (grid - 1)
    i0 = jnp.clip(jnp.floor(g).astype(jnp.int32), 0, grid - 2)
    f = g - i0
    cells, weights = [], []
    for corner in itertools.product((0, 1), repeat=D):
        cells.append(
            idx * grid ** D
            + sum((i0[:, a] + c) * grid ** (D - 1 - a) for a, c in enumerate(corner)))
        weights.append(
            math.prod((f[:, a] if c else 1.0 - f[:, a]) for a, c in enumerate(corner)))
    lattice = jnp.zeros(num_segments * grid ** D, x.dtype)
    for cell, w in zip(cells, weights):
        lattice = lattice.at[cell].add(jnp.where(valid, w, 0.0))
    density = sum(lattice[cell] * w for cell, w in zip(cells, weights))
    # NOTE: An invalid point may sit where no valid one deposited, at density zero, so its weight
    # is set rather than scaled
    return jnp.where(valid, 1.0 / density, 0.0)
