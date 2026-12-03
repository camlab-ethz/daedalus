"""A trained downstream operator: the frozen autoencoder, the processor and the normalization.

Usage:

    from daedalus.downstream import load
    operator = load('runs/template')
    u_out = operator(x, u_inp)  # x [B, N, D], u_inp [B, N, C_in] raw -> u_out [B, N, C_out] raw

A time-dependent operator (a task with a `time` block) is conditioned on the lead time of a
prediction, and rolls a state out from the first snapshot to the last:

    u_t = operator(x, u_inp, lead_time=0.25)   # one application, the lead time normalized
    u_T = operator.rollout(x, u_inp)           # the rollout of the task: the state at the end

An operator directory, as `save` writes it, holds

    configs.json    the training config, which names the backbone checkpoint;
    processor.eqx   the weights of the processor;
    metadata.json   the numbers of channels, their normalization statistics, and the scores.
"""

import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp

import daedalus
from daedalus.model import Autoencoder
from daedalus.processor import Processor

#: The marching strategies: the state at t + tau from the input state u, the processor's output y
#: and the lead time tau (`output`: y is the state; `residual`: the change; `derivative`: the
#: change per unit of normalized time)
ADVANCE = {
    'output': lambda u, y, tau: y,
    'residual': lambda u, y, tau: u + y,
    'derivative': lambda u, y, tau: u + tau * y,
}
#: The field the processor is trained to produce, from the input state u, the state v at t + tau
#: and the lead time tau
TARGET = {
    'output': lambda u, v, tau: v,
    'residual': lambda u, v, tau: v - u,
    'derivative': lambda u, v, tau: (v - u) / tau,
}

#: The normalization statistics of an operator, each [C] per channel
STATISTICS = ('mean_inp', 'std_inp', 'mean_out', 'std_out')


class Operator(eqx.Module):
    """An operator from input functions to output functions on the same points.

    It normalizes the input channels, partitions the points and encodes the inputs with the frozen
    backbone, maps their code with the processor, decodes the output code at the same points, and
    de-normalizes the output channels. The normalization is per channel, by the mean and the
    standard deviation [C] over the training split. With `chunks` > 1, the clouds are encoded and
    decoded in chunks (see `daedalus/model.py`), for clouds too large to encode at once.
    """

    backbone: Autoencoder
    processor: Processor
    mean_inp: jax.Array
    std_inp: jax.Array
    mean_out: jax.Array
    std_out: jax.Array
    partitions: int = eqx.field(static=True)
    chunks: int = eqx.field(static=True, default=1)
    #: A time-dependent operator: its marching strategy, the input channel of every output
    #: channel, and its rollout (the steps, the steps of one application, the normalized lead
    #: time of one step); None otherwise
    marching: str | None = eqx.field(static=True, default=None)
    evolving: tuple | None = eqx.field(static=True, default=None)
    rollout_steps: tuple | None = eqx.field(static=True, default=None)

    def encode(self, x: jax.Array, u_inp: jax.Array, rngkey: jax.Array | None = None):
        """The code of raw input functions u_inp [B, N, C_in] on points x [B, N, D].

        Returns (assignments, s, f), as `Autoencoder.encode`.
        """
        u = (u_inp - self.mean_inp) / self.std_inp
        return self.backbone.encode(x, u, self.partitions, rngkey, self.chunks)

    def condition(self, lead_time, batch: int):
        """The condition [B, 1] of a lead time (a scalar or [B]), or None for a static task."""
        if self.marching is None:
            return None
        assert lead_time is not None, 'a time-dependent operator needs the lead time'
        return jnp.broadcast_to(jnp.asarray(lead_time, jnp.float32).reshape(-1, 1), (batch, 1))

    def process(self, s, f, x: jax.Array, assignments: jax.Array,
                rngkey: jax.Array | None = None, lead_time=None) -> jax.Array:
        """Map an input code (s, f) and decode it at the points x [B, N, D] with the partition
        `assignments` of the encoding (or its `Chunks` layout); returns the processor's raw
        output [B, N, C_out] (for a time-dependent task, the field of its marching)."""
        s, f = self.processor(s, f, rngkey, self.condition(lead_time, f.shape[0]))
        return self.backbone.decode(s, f, x, assignments) * self.std_out + self.mean_out

    def __call__(self, x: jax.Array, u_inp: jax.Array, rngkey: jax.Array | None = None,
                 lead_time=None) -> jax.Array:
        """The raw output functions [B, N, C_out] of the raw input functions u_inp [B, N, C_in]
        on the points x [B, N, D]. The key draws the partitions (fixed ones without a key). A
        time-dependent operator predicts the state at the normalized `lead_time` (a scalar or
        [B]) from the state u_inp."""
        # NOTE: The encoder and the processor are compiled apart: XLA has been seen to miscompile
        # the encoder fused with a processor into one graph, so keep them in separate jitted calls
        # when you jit your own
        assignments, s, f = _encode(self, x, u_inp, rngkey)
        y = _process(self, s, f, x, assignments, None, lead_time)
        if self.marching is None:
            return y
        tau = jnp.asarray(lead_time, jnp.float32).reshape(-1, 1, 1)
        return ADVANCE[self.marching](u_inp[..., jnp.asarray(self.evolving)], y, tau)

    def rollout(self, x: jax.Array, u_inp: jax.Array, steps: int | None = None,
                window: int | None = None, rngkey: jax.Array | None = None,
                every_step: bool = False):
        """Roll the raw state u_inp [B, N, C_in] out by `steps` unit steps (all the steps of the
        task by default), `window` unit steps per application (the task's inference window by
        default), and return the raw state at the end [B, N, C_out] (with `every_step`, the list
        of the states after every unit step under `output` marching, and after every application
        otherwise).

        With `output` marching the rollout stays in the latent space: the inputs are encoded once,
        the processor steps their code (`Processor.rollout`), and only the states asked for are
        decoded. A `residual` or `derivative` prediction is a change of the fields, which cannot
        be added in the latent space: every application decodes, adds and encodes again.
        """
        assert self.marching is not None, 'only a time-dependent operator rolls out'
        total, default_window, unit = self.rollout_steps
        steps = total if (steps is None) else steps
        window = default_window if (window is None) else window
        if self.marching == 'output':
            assignments, s, f = _encode(self, x, u_inp, rngkey)
            states = _rollout(self, s, f, steps, window, unit)
            decode = states if every_step else states[-1:]
            out = [_decode(self, s_k, f_k, x, assignments) for s_k, f_k in decode]
            return out if every_step else out[0]
        idx = jnp.asarray(self.evolving)
        u, out, done = u_inp, [], 0
        while done < steps:
            block = min(window, steps - done)
            tau = block * unit
            state = self(x, u, rngkey, tau)
            u = u.at[..., idx].set(state)
            done += block
            out.append(state)
        return out if every_step else out[-1]


_encode = eqx.filter_jit(Operator.encode)
_process = eqx.filter_jit(Operator.process)


@eqx.filter_jit
def _rollout(operator, s, f, steps, window, unit):
    return operator.processor.rollout(s, f, steps, window, unit, operator.evolving)


@eqx.filter_jit
def _decode(operator, s, f, x, assignments):
    return operator.backbone.decode(s, f, x, assignments) * operator.std_out + operator.mean_out


def save(directory: str | Path, operator: Operator, configs: dict, metadata: dict | None = None):
    """Write an operator to a directory.

    Args:
        directory: The directory; created if needed, and its files overwritten.
        operator: The operator.
        configs: The training config, written as `configs.json`.
        metadata: Anything else to write into `metadata.json` (e.g. the scores).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / 'configs.json', 'w') as f:
        json.dump(configs, f, indent=2)
    with open(directory / 'processor.eqx', 'wb') as f:
        eqx.tree_serialise_leaves(f, operator.processor)
    channels = {
        'channels_inp': operator.processor.channels_inp,
        'channels_out': operator.processor.channels_out,
    }
    if operator.marching is not None:
        channels['time'] = {'evolving': list(operator.evolving),
                            'rollout_steps': list(operator.rollout_steps)}
    stats = {k: getattr(operator, k).tolist() for k in STATISTICS}
    with open(directory / 'metadata.json', 'w') as f:
        json.dump(channels | stats | (metadata or {}), f, indent=2)


def build(configs: dict, backbone: Autoencoder, channels_inp: int, channels_out: int,
          stats: dict, rngkey: jax.Array, time: dict | None = None) -> Operator:
    """A freshly initialized operator.

    Args:
        configs: The training config; its `processor` block holds the arguments of `Processor`
            and its `partitions` the number of partitions.
        backbone: The frozen autoencoder.
        channels_inp: The number of input channels.
        channels_out: The number of output channels.
        stats: The normalization statistics `mean_inp`, `std_inp`, `mean_out`, `std_out`.
        rngkey: The key of the initialization of the processor.
        time: For a time-dependent task: `evolving` (the input channel of every output channel)
            and `rollout_steps` (steps, window, unit lead time, see `Operator`).
    """
    processor = Processor(
        dim=backbone.encoder.dim,
        latent_dim=backbone.encoder.latent_dim,
        channels_inp=channels_inp,
        channels_out=channels_out,
        **configs['processor'],
        condition_dim=0 if (time is None) else 1,
        rngkey=rngkey,
    )
    stats = {k: jnp.asarray(stats[k], jnp.float32) for k in STATISTICS}
    timing = {} if (time is None) else {
        'marching': configs.get('marching', 'output'), 'evolving': tuple(time['evolving']),
        'rollout_steps': tuple(time['rollout_steps'])}
    return Operator(backbone=backbone, processor=processor, partitions=configs['partitions'],
                    chunks=configs.get('chunks', 1), **stats, **timing)


def load_backbone(configs: dict) -> Autoencoder:
    """The backbone a training config names, with the partitioner overrides of its optional
    `partitioner` block and its optional `backbone_checkpointing` (see `daedalus.load`)."""
    return daedalus.load(configs['backbone'], configs.get('backbone_checkpointing', False),
                         **configs.get('partitioner', {}))


def load(directory: str | Path) -> Operator:
    """Load an operator that `save` wrote; its backbone is loaded from the checkpoint its config
    names."""
    directory = Path(directory)
    with open(directory / 'configs.json') as f:
        configs = json.load(f)
    with open(directory / 'metadata.json') as f:
        metadata = json.load(f)
    operator = build(configs, load_backbone(configs), metadata['channels_inp'],
                     metadata['channels_out'], metadata, jax.random.PRNGKey(0),
                     metadata.get('time'))
    with open(directory / 'processor.eqx', 'rb') as f:
        processor = eqx.tree_deserialise_leaves(f, operator.processor)
    return eqx.tree_at(lambda o: o.processor, operator, processor)
