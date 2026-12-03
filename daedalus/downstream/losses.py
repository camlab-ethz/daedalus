"""The losses and the error metric of the downstream training.

    relative_l1   the error metric, and the physical loss: the relative L1 error of decoded fields;
    loss_weights  the weights of the latent loss, computed from the target alone;
    latent_loss   the error of a predicted code against the code of the target, weighted so that
                  it estimates the relative L1 error of the decoded prediction.
"""

import jax
import jax.numpy as jnp

from daedalus.model import Chunks, chunk_ids, pad_coordinates

#: The floor of the squared chords under their square roots, whose gradient is infinite at an
#: exact prediction
LOSS_FLOOR = 1e-08


def relative_l1(u: jax.Array, u_hat: jax.Array, exclude_percentile: float = 0.0) -> jax.Array:
    """The relative L1 error [B] of the functions u_hat [B, N, C] against u.

    The error is computed per channel, |u_hat - u|_1 / |u|_1 over the points, and averaged over
    the channels. A NaN of u is a missing value and counts nowhere. With `exclude_percentile` q >
    0, the points of a function where |u| is above its (100 - q)-th percentile (per sample and
    channel, over the values that are not missing) count nowhere either.
    """
    valid = jnp.isfinite(u)
    if exclude_percentile:
        magnitude = jnp.where(valid, jnp.abs(u), jnp.nan)
        threshold = jnp.nanpercentile(magnitude, 100.0 - exclude_percentile, axis=1, keepdims=True)
        valid = valid & (magnitude <= threshold)
    u, u_hat = jnp.where(valid, u, 0.0), jnp.where(valid, u_hat, 0.0)
    error = jnp.sum(jnp.abs(u_hat - u), axis=1) / jnp.maximum(jnp.sum(jnp.abs(u), axis=1), 1e-12)
    return jnp.mean(error, axis=-1)


def _partition_masses(sigma, x, u, xshift, xscale, ushift, assignments):
    """The masses (A_p, N_p) [P, C] of the partitions of ONE function u [N, C] on its points x
    [N, D] with their assignments [E, 2] (see `loss_weights`)."""
    src, dst = assignments[:, 0], assignments[:, 1]
    N, P = x.shape[0], xshift.shape[0]
    # The decoder's weight of every edge in the average of its point: the Gaussian partition of
    # unity, or the plain mean
    if sigma is None:
        pi = jnp.ones(src.shape)
    else:
        r2 = jnp.sum(jnp.square((x[src] - xshift[dst]) / xscale[dst]), axis=-1)
        logw = -0.5 * r2 / sigma ** 2
        pi = jnp.exp(logw - jax.ops.segment_max(logw, src, num_segments=N)[src])
    pi = pi / jax.ops.segment_sum(pi, src, num_segments=N)[src]
    valid = jnp.isfinite(u)
    u = jnp.where(valid, u, 0.0)
    pi = pi[:, None] * valid[src]
    Np = jax.ops.segment_sum(pi, dst, num_segments=P)
    Ap = jax.ops.segment_sum(pi * jnp.abs(u[src] - ushift[dst]), dst, num_segments=P)
    return Ap, Np


def loss_weights(backbone, s, x: jax.Array, u: jax.Array, assignments):
    """The weights (w_emb, w_st) [B, P, C] of the latent loss, from the target alone: (A_p, N_p) /
    |u|_1 of `partition_masses`."""
    Ap, Np, U = partition_masses(backbone, s, x, u, assignments)
    return Ap / U[:, None], Np / U[:, None]


def partition_masses(backbone, s, x: jax.Array, u: jax.Array, assignments):
    """The parts (A_p [B, P, C], N_p [B, P, C], |u|_1 [B, C]) of the weights of the latent loss.

    With pi_p(x) the weight of partition p in the decoder's average at a point x, |u|_1 the L1
    norm of a function u over the points, and ushift_p the value shift of p in the target code s,

        N_p = sum_x pi_p(x)                       the weight of partition p in the points,
        A_p = sum_x pi_p(x) |u(x) - ushift_p|     its varying mass,

    and w_emb = A_p / |u|_1, w_st = N_p / |u|_1. Missing (NaN) values are skipped. |u|_1 is
    floored at the smallest normal float. `assignments`
    are those of the encoding of the target, or its `Chunks` layout, chunk by chunk.
    """
    x = pad_coordinates(x, backbone.decoder.dim)
    sigma = backbone.decoder.pou_sigma

    def masses(x, u, xshift, xscale, ushift, assignments):
        return jax.vmap(lambda *a: _partition_masses(sigma, *a))(
            x, u, xshift, xscale, ushift, assignments)

    if isinstance(assignments, Chunks):
        layout = assignments
        B, chunks, n = layout.centers.shape[:3]
        ids = chunk_ids(x, chunks)

        def chunk(c):
            idx, x_c, asg = backbone.chunk(x, ids, layout, c)

            def part(a):
                return jax.lax.dynamic_slice_in_dim(a, c * n, n, axis=1)

            u_c = jnp.take_along_axis(u, idx[..., None], axis=1)
            return masses(x_c, u_c, part(s[0]), part(s[1]), part(s[2]), asg)

        Ap, Np = jax.lax.map(chunk, jnp.arange(chunks))

        def merge(a):  # [chunks, B, n, C] -> [B, chunks * n, C]
            return jnp.swapaxes(a, 0, 1).reshape(B, chunks * n, a.shape[-1])

        Ap, Np = merge(Ap), merge(Np)
    else:
        Ap, Np = masses(x, u, s[0], s[1], s[2], assignments)
    U = jnp.sum(jnp.abs(jnp.where(jnp.isfinite(u), u, 0.0)), axis=1)
    return Ap, Np, jnp.maximum(U, jnp.finfo(jnp.float32).tiny)


def latent_terms(s_pred, f_pred, s_tgt, f_tgt, weights):
    """The two per-function terms [B] of the latent loss (see `latent_loss`), each averaged over
    the channels: the embedding term l_emb and the static term l_st."""
    w_emb, w_st = weights
    # NOTE: An empty partition has a zero embedding and zero weights: its cosine is taken as 0
    # rather than 0 / 0
    norms = jnp.linalg.norm(f_pred, axis=-1) * jnp.linalg.norm(f_tgt, axis=-1)
    cos = jnp.sum(f_pred * f_tgt, axis=-1) / jnp.where(norms > 0, norms, 1.0)
    chord = jnp.sqrt(jnp.maximum(2.0 * (1.0 - cos), LOSS_FLOOR))
    embedding = jnp.sum(w_emb * chord, axis=1)

    def scale(s):
        return jnp.exp(jnp.clip(s[3], -30.0, 30.0))

    static = w_st * (jnp.abs(s_pred[2] - s_tgt[2]) + jnp.abs(scale(s_pred) - scale(s_tgt)))
    static = jnp.sum(static, axis=1)
    return jnp.mean(embedding, axis=-1), jnp.mean(static, axis=-1)


def latent_loss(s_pred, f_pred, s_tgt, f_tgt, weights, static_loss_weight: float) -> jax.Array:
    """The latent loss [B] of every function of a batch.

    The loss is (l_emb + w l_st) / (1 + w), with w = `static_loss_weight` and

        l_emb = sum_p w_emb,p d_p,
        l_st  = sum_p w_st,p (|d ushift_p| + |d exp(uscale_p)|),

    per channel and averaged over the channels, where d_p = sqrt(2 (1 - cos)) is the chord between
    the directions of a partition's predicted and target embeddings, and d ushift_p and
    d exp(uscale_p) are the errors of its value shift and scale. Each term estimates the relative
    L1 error it causes in the decoded field (see `loss_weights`).
    """
    embedding, static = latent_terms(s_pred, f_pred, s_tgt, f_tgt, weights)
    return (embedding + static_loss_weight * static) / (1.0 + static_loss_weight)
