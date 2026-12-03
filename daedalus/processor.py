"""The processor: a transformer over the codes of the partitions.

The processor maps the code of the input functions of a downstream task to the code of its output
functions. It is trained on top of a frozen autoencoder (see `daedalus/downstream`):

    x, u_inp --encode--> (s, f) --processor--> (s_out, f_out) --decode at x--> u_out

Every partition is one token. The lift reads the static frame and the embedding of every input
channel of a partition, and the read-out writes the value frame and the embedding of every output
channel. The geometry frame (xshift, xscale) is copied from the input, so that the output code
lives on the partitions of the input and decodes with the assignments of the input.

Shapes: B functions, P partitions, D the spatial dimension of the backbone, C_in and C_out the
input and output channels, d_zeta the latent dimension. A code is the pair of `daedalus/model.py`:

    s: (xshift [B, P, D], xscale [B, P, D], ushift [B, P, C], uscale [B, P, C])
    f: [B, P, C, d_zeta]
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp

from daedalus.nn import MIXED_PRECISION_COMPUTE_DTYPE, FeedForward, orthogonal_update, rms_norm
from daedalus.partition import curve_codes

# Bits per axis of the Morton curve that orders the tokens for patching (`members` > 1), per
# spatial dimension
CURVE_BITS = {2: 8, 3: 8}
# The hidden width of the FiLM networks of a conditioned processor
CONDITIONING_HIDDEN = 64


def zero_last_layer(ff: FeedForward) -> FeedForward:
    """The network with the weight and the bias of its last layer zeroed: it outputs zero until it
    is trained."""
    last = ff.layers[-1]
    return eqx.tree_at(lambda f: (f.layers[-1].weight, f.layers[-1].bias), ff,
                       (jnp.zeros_like(last.weight), jnp.zeros_like(last.bias)))


def bf16_attention_supported() -> bool:
    """Whether the device can run the attention matmuls in bfloat16 (NVIDIA GPUs before Ampere,
    of compute capability below 8.0, cannot; CPUs can)."""
    device = jax.devices()[0]
    return (device.platform != 'gpu') or (float(device.compute_capability) >= 8.0)


def random_order(key, batch: int, n: int):
    """A random permutation of n tokens per function [batch, n]; the identity without a key."""
    if key is None:
        return jnp.broadcast_to(jnp.arange(n), (batch, n))
    return jnp.argsort(jax.random.uniform(key, (batch, n)), axis=1)


def curve_order(key, x, bits: int):
    """The order of the points x [batch, n, D] along a Morton curve -> [batch, n].

    The curve is randomly rotated per function by `key` (a fixed rotation without a key), so that
    consecutive tokens are spatial neighbours, but grouped differently for every key.
    """
    keys = jax.random.split(jax.random.PRNGKey(0) if (key is None) else key, x.shape[0])
    return jax.vmap(lambda k, x: jnp.argsort(curve_codes(k, x, bits)))(keys, x)


def patch_tokens(h, order, members: int):
    """Concatenate every run of `members` consecutive embeddings along `order` into one token:
    h [batch, n, e], order [batch, n] -> [batch, n / members, members e]."""
    batch, n, e = h.shape
    h = jnp.take_along_axis(h, order[:, :, None], axis=1)
    return h.reshape(batch, n // members, members * e)


def split_tokens(tokens, order):
    """Invert `patch_tokens`: tokens [batch, n / members, members e] and the order [batch, n]
    they were patched along -> the embeddings [batch, n, e] in their original order."""
    batch, n = order.shape
    h = tokens.reshape(batch, n, -1)
    return jnp.take_along_axis(h, jnp.argsort(order, axis=1)[:, :, None], axis=1)


def repatch_tokens(tokens, old, new, members: int):
    """Re-patch tokens patched along the order `old` as if they had been patched along `new`, in
    one gather (`split_tokens` and then `patch_tokens`)."""
    batch, n = old.shape
    h = tokens.reshape(batch, n, -1)
    idx = jnp.take_along_axis(jnp.argsort(old, axis=1), new, axis=1)
    return jnp.take_along_axis(h, idx[:, :, None], axis=1).reshape(batch, n // members, -1)


def rope_nd(x, positions, n_tokens: int):
    """Rotary position embedding of queries or keys in D dimensions.

    The head dimensions of x [..., g, heads, head_dim] are cut into D groups of 2 k dimensions,
    k = head_dim // (2 D), and group a is turned by coordinate a of the positions [..., g, D] of
    the tokens, as k pairs at geometric frequencies from pi / 2 (a wavelength of twice the domain
    [-1, 1]) to pi n_tokens^(1 / D) (about the spacing of `n_tokens` tokens spread over it). The
    dimensions left over are not turned. The dot product of a rotated query and a rotated key then
    depends on the offset between their tokens alone. Computed in float32.
    """
    hd, D = x.shape[-1], positions.shape[-1]
    k = hd // (2 * D)
    assert k >= 1, f'RoPE in {D}D needs a head dimension ({hd}) of at least {2 * D}'
    freqs = (math.pi / 2) * (2 * n_tokens ** (1 / D)) ** (jnp.arange(k) / max(k - 1, 1))
    dtype = x.dtype
    x = x.astype(jnp.float32)
    out = []
    for axis in range(D):
        group = x[..., 2 * k * axis:2 * k * (axis + 1)]
        angle = positions[..., None, axis:axis + 1].astype(jnp.float32) * freqs
        cos, sin = jnp.cos(angle), jnp.sin(angle)
        x1, x2 = jnp.split(group, 2, axis=-1)
        out += [x1 * cos - x2 * sin, x1 * sin + x2 * cos]
    out.append(x[..., 2 * k * D:])
    return jnp.concatenate(out, axis=-1).astype(dtype)


class WindowedAttention(eqx.Module):
    """Multi-head self-attention within `windows` equal windows of the tokens.

    The tokens are grouped into windows by an order the caller draws (a random order gives
    windows of random tokens from the whole domain); one window is full self-attention. The
    queries and the keys carry rotary embeddings of the positions of the tokens (`rope_nd`), the
    only way the attention sees where a token lies.

    Args:
        width: The width of the tokens.
        heads: The number of attention heads; must divide `width`.
        windows: The number of windows.
        mixed_precision: Whether to run the projections (and, where the device can, the
            attention) in bfloat16.
        backend: The `implementation` of `jax.nn.dot_product_attention`: None (the default),
            'xla' or 'cudnn'.
        rngkey: The key of the initialization.
    """

    qkv: eqx.nn.Linear
    out: eqx.nn.Linear
    heads: int = eqx.field(static=True)
    windows: int = eqx.field(static=True)
    mixed_precision: bool = eqx.field(static=True)
    backend: str | None = eqx.field(static=True)

    def __init__(self, width: int, heads: int, windows: int, mixed_precision: bool,
                 backend: str | None, *, rngkey):
        assert width % heads == 0, (
            f'attention_width ({width}) must be divisible by attention_heads ({heads})')
        keys = jax.random.split(rngkey)
        self.qkv = eqx.nn.Linear(width, 3 * width, use_bias=False, key=keys[0])
        self.out = eqx.nn.Linear(width, width, use_bias=False, key=keys[1])
        self.heads = heads
        self.windows = windows
        self.mixed_precision = mixed_precision
        self.backend = backend

    def __call__(self, h, order, positions):
        """Attend.

        Args:
            h: [batch, t, width] the tokens.
            order: [batch, t] the order that groups the windows (None with one window).
            positions: [batch, t, D] the positions of the tokens.

        Returns:
            [batch, t, width] the attention output, in the original order of the tokens.
        """
        batch, t, width = h.shape
        w = self.windows
        if w > 1:
            h = jnp.take_along_axis(h, order[:, :, None], axis=1)
            positions = jnp.take_along_axis(positions, order[:, :, None], axis=1)
        h = h.reshape(batch * w, t // w, width)
        positions = positions.reshape(batch * w, t // w, -1)
        # NOTE: Under mixed precision the projections run in bfloat16, and so does the attention
        # where the device can
        matmul = MIXED_PRECISION_COMPUTE_DTYPE if self.mixed_precision else h.dtype
        q, k, v = jnp.split(h.astype(matmul) @ self.qkv.weight.T.astype(matmul), 3, axis=-1)
        q, k, v = (a.reshape(batch * w, t // w, self.heads, -1) for a in (q, k, v))
        q, k = rope_nd(q, positions, t), rope_nd(k, positions, t)
        bf16 = (self.backend == 'cudnn') or (self.mixed_precision and bf16_attention_supported())
        dtype = jnp.bfloat16 if bf16 else h.dtype
        a = jax.nn.dot_product_attention(
            q.astype(dtype), k.astype(dtype), v.astype(dtype), implementation=self.backend)
        a = a.reshape(batch * w, t // w, width).astype(matmul)
        a = (a @ self.out.weight.T.astype(matmul)).astype(h.dtype).reshape(batch, t, width)
        if w > 1:
            a = jnp.take_along_axis(a, jnp.argsort(order, axis=1)[:, :, None], axis=1)
        return a


class ProcessorUnit(eqx.Module):
    """Windowed attention and then a position-wise feed-forward network.

    Each of the two is folded into the RMS-normalized tokens by an orthogonal update of learned
    strength (`log_alpha_*`, stored as a logarithm) and a weight-free RMS norm. A conditioned unit
    (a time-continuous operator, `condition_dim` > 0) also modulates what each of the two reads by
    the condition, FiLM: (1 + gamma) h + beta, with gamma and beta from one network of the
    condition (`film`), which starts at zero. The tokens the updates fold into stay RMS-normalized.
    """

    attention: WindowedAttention
    ff: FeedForward
    log_alpha_attention: jax.Array
    log_alpha_ff: jax.Array
    film: FeedForward | None = None

    def __init__(self, width: int, heads: int, hidden_layers: int,
                 hidden_dimension_multiplier: int, windows: int, init_log_alpha: float,
                 mixed_precision: bool, backend: str | None, condition_dim: int = 0, *, rngkey):
        keys = jax.random.split(rngkey)
        self.attention = WindowedAttention(
            width, heads, windows, mixed_precision, backend, rngkey=keys[0])
        self.ff = FeedForward(
            width, [hidden_dimension_multiplier * width] * hidden_layers + [width],
            mixed_precision=mixed_precision, rngkey=keys[1])
        self.log_alpha_attention = jnp.array(init_log_alpha)
        self.log_alpha_ff = jnp.array(init_log_alpha)
        self.film = zero_last_layer(FeedForward(
            condition_dim, [CONDITIONING_HIDDEN, 4 * width], mixed_precision=False,
            rngkey=jax.random.fold_in(rngkey, 1))) if condition_dim else None

    def __call__(self, h, order, positions, condition=None):
        if self.film is None:
            read_attention = read_ff = (lambda h: h)
        else:
            gamma_a, beta_a, gamma_f, beta_f = jnp.split(
                jax.vmap(self.film)(condition)[:, None, :].astype(h.dtype), 4, axis=-1)
            read_attention = (lambda h: (1 + gamma_a) * h + beta_a)
            read_ff = (lambda h: (1 + gamma_f) * h + beta_f)
        a = self.attention(read_attention(h), order, positions)
        h = rms_norm(orthogonal_update(h, a, jnp.exp(self.log_alpha_attention)))
        u = jax.vmap(jax.vmap(self.ff))(read_ff(h))
        return rms_norm(orthogonal_update(h, u, jnp.exp(self.log_alpha_ff)))


class Processor(eqx.Module):
    """A transformer over the codes of the partitions: code -> code.

    1. Lift: every partition's [xshift, xscale, ushift, uscale, embedding] of every input channel
       is mapped to a token of width attention_width / members, RMS-normalized.
    2. Patching (`members` > 1): every run of `members` consecutive tokens along a randomly
       rotated space-filling curve is concatenated into one token of width `attention_width`, so
       that the attention runs over P / members tokens.
    3. Blocks: a block is the `units` distinct units (`ProcessorUnit`), each applied `repeats`
       times, with a long-range orthogonal update around them. The block runs `blocks` times with
       shared weights, every time patched along a new curve. Within a unit, the attention runs
       over `windows` random windows of the tokens, redrawn at every application.
    4. Read-out: the tokens are split back into partitions, and every partition is mapped to the
       value frame (ushift, uscale) and the RMS-normalized embedding of every output channel.

    The positions of the tokens, read by the rotary embeddings of the attention, are the centres
    of the partitions (or the mean centre of a patch). The number of partitions must be divisible
    by `members * windows`.

    A time-continuous operator conditions the processor on the lead time of a prediction
    (`condition_dim` 1): the lift reads it with every partition, and every unit modulates its
    sublayers by it (FiLM, see `ProcessorUnit`). Such a processor predicts the state at any lead
    time from the state now, and rolls a state out in the latent space (`rollout`).

    Args:
        dim: The spatial dimension of the backbone, `model.encoder.dim`.
        latent_dim: The latent dimension of the backbone, `model.encoder.latent_dim`.
        channels_inp: The number of input channels.
        channels_out: The number of output channels.
        attention_width: The width of the tokens; divisible by `members` and `attention_heads`.
        attention_heads: The number of attention heads.
        hidden_layers: The number of hidden layers of the feed-forward network of a unit.
        hidden_dimension_multiplier: The width of those hidden layers, in multiples of
            `attention_width`.
        units: The number of distinct units of a block.
        repeats: The number of applications of every unit in a row.
        blocks: The number of applications of the block, with shared weights.
        windows: The number of attention windows (1: full self-attention).
        members: The number of partitions merged into one token (1: one token per partition).
        mixed_precision: Whether to run the matmuls in bfloat16.
        attention_backend: The `implementation` of `jax.nn.dot_product_attention`: None (the
            default), 'xla' or 'cudnn' (the flash kernel, on recent NVIDIA GPUs).
        checkpointing: Whether to recompute the activations of every unit in the backward pass
            instead of storing them (gradient checkpointing): less memory for a larger model or
            more tokens, at the cost of about one more forward pass. The outputs are the same.
        condition_dim: The width of the condition (the lead time of a time-continuous operator:
            1), or 0 without one.
        rngkey: The key of the initialization.
    """

    lift: FeedForward
    units: tuple
    log_alpha_block: jax.Array
    readout: FeedForward
    dim: int = eqx.field(static=True)
    latent_dim: int = eqx.field(static=True)
    channels_inp: int = eqx.field(static=True)
    channels_out: int = eqx.field(static=True)
    repeats: int = eqx.field(static=True)
    blocks: int = eqx.field(static=True)
    windows: int = eqx.field(static=True)
    members: int = eqx.field(static=True)
    checkpointing: bool = eqx.field(static=True, default=False)
    condition_dim: int = eqx.field(static=True, default=0)

    def __init__(
        self,
        dim: int,
        latent_dim: int,
        channels_inp: int,
        channels_out: int,
        attention_width: int = 256,
        attention_heads: int = 4,
        hidden_layers: int = 1,
        hidden_dimension_multiplier: int = 1,
        units: int = 2,
        repeats: int = 1,
        blocks: int = 1,
        windows: int = 1,
        members: int = 1,
        mixed_precision: bool = True,
        attention_backend: str | None = None,
        checkpointing: bool = False,
        condition_dim: int = 0,
        *,
        rngkey,
    ):
        assert attention_width % members == 0, (
            f'attention_width ({attention_width}) must be divisible by members ({members})')
        self.dim = dim
        self.latent_dim = latent_dim
        self.channels_inp = channels_inp
        self.channels_out = channels_out
        self.repeats = repeats
        self.blocks = blocks
        self.windows = windows
        self.members = members
        self.checkpointing = checkpointing
        self.condition_dim = condition_dim
        width = attention_width // members
        keys = jax.random.split(rngkey, units + 2)
        # A token reads [xshift, xscale, ushift, uscale, embedding] of every input channel, and
        # the read-out writes [ushift, uscale, embedding] of every output channel
        self.lift = FeedForward(
            channels_inp * (2 * dim + 2 + latent_dim) + condition_dim, [width, width],
            postnorm=True,
            norm_use_weight=False, mixed_precision=mixed_precision, rngkey=keys[0])
        self.readout = FeedForward(
            width, [width, channels_out * (2 + latent_dim)], mixed_precision=mixed_precision,
            rngkey=keys[1])
        # NOTE: The unit updates start at alpha = 1 / (4 sqrt(depth)) over all blocks, and the
        # long-range update at alpha = 1
        depth = units * repeats * blocks
        init_log_alpha = - math.log(4.0) - 0.5 * math.log(depth)
        self.units = tuple(
            ProcessorUnit(attention_width, attention_heads, hidden_layers,
                          hidden_dimension_multiplier, windows, init_log_alpha, mixed_precision,
                          attention_backend, condition_dim, rngkey=k)
            for k in keys[2:])
        self.log_alpha_block = jnp.array(0.0)

    def apply_block(self, tokens, positions, rngkey, condition=None):
        """One block on the tokens [batch, t, width] at their positions [batch, t, D].

        The units are applied in turn, each `repeats` times, under one scan over the stacked
        units (the body of a unit compiles once), and the result is folded into the input tokens
        by the long-range update. The key draws the attention windows (fixed without a key).
        """
        batch, t = tokens.shape[:2]
        assert t % self.windows == 0, (
            f'the {t} tokens must be divisible by windows ({self.windows})')
        dynamic = [eqx.filter(unit, eqx.is_array) for unit in self.units]
        stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *dynamic)
        static = eqx.filter(self.units[0], eqx.is_array, inverse=True)

        def step(h, s):
            unit = eqx.combine(jax.tree.map(lambda leaf: leaf[s // self.repeats], stacked), static)
            order = None
            if self.windows > 1:
                key = None if (rngkey is None) else jax.random.fold_in(rngkey, s)
                order = random_order(key, batch, t)
            return unit(h, order, positions, condition), None

        if self.checkpointing:
            step = jax.checkpoint(step)
        h, _ = jax.lax.scan(step, tokens, jnp.arange(len(self.units) * self.repeats))
        return rms_norm(orthogonal_update(tokens, h, jnp.exp(self.log_alpha_block)))

    def __call__(self, s, f, rngkey=None, condition=None):
        """Map a code to a code.

        Args:
            s: The static features of the input functions (xshift, xscale, ushift, uscale).
            f: [B, P, C_in, d_zeta] the embeddings of the input functions.
            rngkey: The key of the curves and the windows (fixed ones without a key).
            condition: [B, condition_dim] the condition of a conditioned processor (the
                normalized lead time), None otherwise.

        Returns:
            The static features (xshift, xscale, ushift [B, P, C_out], uscale [B, P, C_out]) and
            the embeddings [B, P, C_out, d_zeta] of the output functions.
        """
        xshift, xscale, ushift, uscale = s
        B, P, C = f.shape[:3]
        m = self.members
        assert P % m == 0, f'the partitions ({P}) must be divisible by members ({m})'

        def tile(a):
            return jnp.broadcast_to(a[:, :, None, :], (B, P, C, a.shape[-1]))

        x = jnp.concatenate(
            [tile(xshift), tile(xscale), ushift[..., None], uscale[..., None], f], axis=-1)
        x = x.reshape(B, P, -1)
        if self.condition_dim:
            assert condition is not None, 'a conditioned processor needs its condition'
            condition = jnp.asarray(condition, x.dtype).reshape(B, self.condition_dim)
            x = jnp.concatenate(
                [x, jnp.broadcast_to(condition[:, None, :], (B, P, self.condition_dim))], axis=-1)
        # One key per block (its windows) and one per curve of a block
        if rngkey is None:
            keys = [None] * (2 * self.blocks)
        else:
            keys = list(jax.random.split(rngkey, 2 * self.blocks))

        # The curve of every block (none without patching), and the positions of the tokens
        curves = None
        if m > 1:
            curves = [curve_order(k, xshift, CURVE_BITS[self.dim]) for k in keys[self.blocks:]]

        def positions(b):
            if m == 1:
                return xshift
            return patch_tokens(xshift, curves[b], m).reshape(B, P // m, m, -1).mean(axis=2)

        tokens = jax.vmap(jax.vmap(self.lift))(x)
        tokens = tokens if (m == 1) else patch_tokens(tokens, curves[0], m)
        for b in range(self.blocks):
            if (b > 0) and (m > 1):
                tokens = repatch_tokens(tokens, curves[b - 1], curves[b], m)
            tokens = self.apply_block(tokens, positions(b), keys[b], condition)
        tokens = tokens if (m == 1) else split_tokens(tokens, curves[-1])

        y = jax.vmap(jax.vmap(self.readout))(tokens).reshape(B, P, self.channels_out, -1)
        return (xshift, xscale, y[..., 0], y[..., 1]), rms_norm(y[..., 2:])

    def rollout(self, s, f, steps: int, window: int, lead_time: float, evolving, rngkey=None):
        """Roll a state out in the latent space: `steps` unit steps of normalized lead time
        `lead_time` each, from the code (s, f) of the initial state.

        Step j of a window (1 .. `window`) is predicted directly from the window's anchor at lead
        time j `lead_time`, and only at the end of a window is the anchor reset to the latest
        prediction: `window` 1 is plain autoregression, `window` equal to `steps` a single jump
        per step from the initial state. The prediction feeds back as a code, never decoded and
        encoded again, which needs a processor that predicts the state itself (`output`
        marching). The input may hold more channels than the output: `evolving` [C_out] are the
        input channels the outputs step, in output order, and the others (static fields) are
        carried from the initial state.

        Returns:
            The codes [(s, f), ...] of the states after 1, 2, ..., `steps` unit steps.
        """
        assert self.condition_dim == 1, 'a rollout needs a processor conditioned on the lead time'
        assert len(evolving) == self.channels_out, (
            f'{self.channels_out} predicted channels for {len(evolving)} evolving input channels')
        B = f.shape[0]
        idx = jnp.asarray(evolving)
        xshift, xscale, ushift, uscale = s
        states, s_anchor, f_anchor = [], s, f
        for step in range(steps):
            lead = ((step % window) + 1) * lead_time
            condition = jnp.full((B, 1), lead, f.dtype)
            key = None if (rngkey is None) else jax.random.fold_in(rngkey, step)
            states.append(self(s_anchor, f_anchor, key, condition))
            if (step + 1) % window == 0:
                s_pred, f_pred = states[-1]
                f_anchor = f.at[:, :, idx].set(f_pred)
                s_anchor = (xshift, xscale, ushift.at[:, :, idx].set(s_pred[2]),
                            uscale.at[:, :, idx].set(s_pred[3]))
        return states
