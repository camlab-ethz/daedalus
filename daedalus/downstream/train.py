"""Train a processor on a downstream task, on top of a frozen autoencoder.

Usage:

    python -m daedalus.downstream.train --config configs/template.json --output runs/template
    python -m daedalus.downstream.train --output runs/template --resume   # continue a run

See `configs/README.md` for the keys of the config.

Every step draws a batch of the training split and trains the processor on its code, with one of
two losses:

    - 'latent': the error of the predicted code against the code of the targets (encoded on the
      same partitions), weighted so that it estimates the relative L1 error of the decoded
      prediction; the decoder is not run in training;
    - 'physical': the relative L1 error of the decoded prediction.

THE PHASES. A run is counted in functions (samples, or time pairs) seen. It starts with a
`warmup` of small batches (the learning rate rises linearly over it), then the main phase, then a
`cooldown` over the last epochs, by default on the physical loss, which fine-tunes the processor
on what the latent loss only estimates. The learning rate decays as a cosine over the warmup and
the main phase, and holds at `final_learning_rate` over its last `tail_ratio` and the cooldown.

THE DATA. With a `cache` block, the codes of the training and the validation splits are encoded
once (`cache.py`), and the steps read them: a latent step runs the processor and the loss alone,
and a physical step decodes on the cached partitions at the points the readers read the targets
at (a random `physical_space_size` of them per function, or all). Threads build the next batches
while a step runs (`workers.Prefetcher`). Without a cache, every step reads raw samples (reader
processes, `workers.Readers`) and encodes them on fresh random partitions. With several devices
(GPUs), every batch is split over them and the processor replicated (`workers.data_parallel`).

TIME-DEPENDENT TASKS. With a `time` block in the data, every epoch draws one (input snapshot,
output snapshot) pair per training sample at every lead time up to the training window (the
all2all training of RIGNO), and the processor is conditioned on the lead time. The processor
predicts the next state (`output` marching), its change (`residual`) or its rate of change
(`derivative`). The validation predicts every next snapshot of the validation samples; the test
rolls the first snapshot out to the last, in the latent space under `output` marching.

Every `eval_every` epochs, at the start of the cooldown and at the end, the relative L1 error of
the decoded predictions is measured on the validation split; the best operator so far is written
to the output directory (see `operator.py`), and the training state to its `last/`
subdirectory, which `--resume` continues from. At the end, the best operator is tested.
"""

import argparse
import copy
import functools
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from daedalus.downstream import cache as caching
from daedalus.downstream.data import MARCHINGS, _GOLDEN, _splitmix64, make_dataset
from daedalus.downstream.losses import latent_loss, latent_terms, loss_weights
from daedalus.downstream.losses import relative_l1 as relative_l1_raw
from daedalus.downstream.operator import (ADVANCE, TARGET, Operator, build, load, load_backbone,
                                          save)
from daedalus.downstream.workers import (Prefetcher, Readers, data_parallel, default_workers,
                                         shard)
from daedalus.model import Chunks

#: The defaults of the optional keys of a config
DEFAULTS = {
    'chunks': 1, 'eval_every': 1, 'statistics_size': 256, 'marching': None,
    'backbone_checkpointing': False, 'partitioner': {}, 'cache': None,
    'physical_space_size': None, 'validation_space_size': None,
    'warmup': {'functions': 0, 'batch_size': None},
    'cooldown': {'fraction': 0.0, 'batch_size': None, 'loss': 'physical'},
}
#: The default share of the warmup and main steps at the final learning rate
TAIL_RATIO = 0.1
#: The keys of the `optimization` block
OPTIMIZATION_KEYS = ('learning_rate', 'final_learning_rate', 'tail_ratio', 'weight_decay', 'eps',
                     'relative_gradient_clipping', 'loss_exclude_percentile')


def error_metric(configs: dict):
    """The relative L1 error of a config: `relative_l1` with the points where |u| is in its top
    `optimization.loss_exclude_percentile` percent left out (none by default), for the physical
    loss and every error reported."""
    q = float(configs.get('optimization', {}).get('loss_exclude_percentile') or 0.0)
    assert 0.0 <= q < 100.0, f'optimization.loss_exclude_percentile {q}: from 0 to below 100'
    return functools.partial(relative_l1_raw, exclude_percentile=q)


class Phase(NamedTuple):
    """A phase of a run: its name, batch size and loss."""
    name: str
    batch_size: int
    loss: str


def log(message: str):
    print(message, flush=True)


def with_defaults(configs: dict) -> dict:
    """A config with the defaults of its optional keys."""
    configs = copy.deepcopy(configs)
    for k, v in DEFAULTS.items():
        if isinstance(v, dict) and (k not in ('partitioner',)):
            configs[k] = v | (configs.get(k) or {})
        else:
            configs.setdefault(k, v)
    opt = configs['optimization']
    opt.setdefault('tail_ratio', TAIL_RATIO)
    unknown = set(opt) - set(OPTIMIZATION_KEYS)
    assert not unknown, f'unknown keys in the optimization block: {sorted(unknown)}'
    return configs


# ------------------------------------------------------------------------------------------------
# Statistics and optimizer


class Moments:
    """The running count, sum and sum of squares [C] of the finite values of fields [..., C]."""

    def __init__(self):
        self.n = self.s = self.q = 0.0

    def add(self, u: np.ndarray):
        u = u.reshape(-1, u.shape[-1]).astype(np.float64)
        ok = np.isfinite(u)
        u = np.where(ok, u, 0.0)
        self.n, self.s, self.q = self.n + ok.sum(0), self.s + u.sum(0), self.q + (u ** 2).sum(0)

    def finish(self):
        mean = self.s / np.maximum(self.n, 1)
        std = np.sqrt(np.maximum(self.q / np.maximum(self.n, 1) - mean ** 2, 0.0))
        return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)


def statistics(dataset, readers: Readers, size: int, batch_size: int,
               marching: str | None = None) -> dict:
    """The mean and the standard deviation [C] of every input and output channel over (up to)
    the first `size` samples of the training split, skipping missing values, accumulated in
    float64 over batches read by the readers.

    For a time-dependent task, the inputs are taken at every snapshot, and the outputs are the
    targets of the marching: the evolving input channels themselves (`output`), or the targets of
    every pair of the training window (`residual`, `derivative`)."""
    size = min(len(dataset), size)
    inp, out = Moments(), Moments()
    batches = [np.arange(s, min(s + batch_size, size)) for s in range(0, size, batch_size)]
    pairing = dataset.time
    rows = None if (pairing is None) else caching.Rows(dataset, 'train', 1, marching)
    for b, (_, u_inp, u_out) in zip(batches, readers.map(
            [caching.snapshot_job(dataset, b) for b in batches])):
        if pairing is None:
            inp.add(u_inp)
            out.add(u_out)
            continue
        u = u_inp.reshape(len(b), pairing.steps + 1, *u_inp.shape[1:])
        inp.add(u)
        if marching == 'output':
            out.add(u[..., list(dataset.evolving)])
        else:
            for u_b in u:
                out.add(rows.fields(u_b, marching)['pairs'])
    (mean_inp, std_inp), (mean_out, std_out) = inp.finish(), out.finish()
    return {'mean_inp': mean_inp, 'std_inp': std_inp, 'mean_out': mean_out, 'std_out': std_out}


def schedule(configs: dict, steps: int, warmup_steps: int):
    """The learning rate: a linear warmup over `warmup_steps`, a cosine decay to
    `final_learning_rate` over the first 1 - `tail_ratio` of the `steps`, then constant (also
    past `steps`, over a cooldown)."""
    peak, tail = configs['learning_rate'], configs['final_learning_rate']
    warmup_steps = min(warmup_steps, steps - 1)
    decay_end = max(round((1.0 - configs['tail_ratio']) * steps), warmup_steps + 1)
    return optax.join_schedules(
        schedules=[optax.linear_schedule(0.0, peak, warmup_steps),
                   optax.cosine_decay_schedule(peak, decay_end - warmup_steps, alpha=tail / peak),
                   optax.constant_schedule(tail)],
        boundaries=[warmup_steps, decay_end])


def optimizer(configs: dict, steps: int, warmup_steps: int = 0) -> optax.GradientTransformation:
    """AdamW on the `schedule`. The gradients are clipped to a global norm of one and, parameter
    by parameter, to `relative_gradient_clipping` times the parameter's norm (adaptive gradient
    clipping). The strengths of the orthogonal updates (`log_alpha*`) are not decayed. A step
    with a non-finite gradient is skipped.

    Args:
        configs: The `optimization` block of the config.
        steps: The steps of the schedule (the warmup and the main phase).
        warmup_steps: The steps of the linear warmup.
    """
    configs = {'tail_ratio': TAIL_RATIO} | configs

    def mask(params):
        return jax.tree_util.tree_map_with_path(
            lambda path, _: not getattr(path[-1], 'name', '').startswith('log_alpha'), params)

    return optax.apply_if_finite(optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adaptive_grad_clip(configs['relative_gradient_clipping']),
        optax.adamw(schedule(configs, steps, warmup_steps), eps=configs['eps'],
                    weight_decay=configs['weight_decay'], mask=mask),
    ), max_consecutive_errors=16)


# ------------------------------------------------------------------------------------------------
# Batches


def pad(tree, multiple: int):
    """A batch (a tree of arrays along their first axis) padded to a multiple of `multiple` by
    repeating its last sample, and its real size."""
    size = jax.tree.leaves(tree)[0].shape[0]
    extra = -size % multiple
    if not extra:
        return tree, size
    return jax.tree.map(lambda a: np.concatenate([a, np.repeat(a[-1:], extra, 0)]), tree), size


def subset_layout(layout, points: np.ndarray | None, N: int, partitions: int):
    """The assignments of the subset `points` [B, K] of the N points of every function (see
    `cache.restrict_assignments`), padded to K + E - N edges: every point keeps its own edge, so
    that a subset never has more, and the shape is the same for every batch. A `Chunks` layout,
    or all the points (None), is kept as it is."""
    if (points is None) or isinstance(layout, Chunks):
        return layout
    K, E = points.shape[1], layout.shape[1]
    return caching.restrict_assignments(layout, points, partitions, K + E - N)


def at_points(x, u, points):
    """The points `points` [B, K] of x [B, N, D] and u [B, N, C], and one extra point (a copy of
    the first, with missing values) for the padding edges of `subset_layout`."""
    if points is None:
        return x, u
    x = np.take_along_axis(x, points[..., None], 1)
    u = np.take_along_axis(u, points[..., None], 1)
    nan = np.full((u.shape[0], 1, u.shape[2]), np.nan, np.float32)
    return np.concatenate([x, x[:, :1]], 1), np.concatenate([u, nan], 1)


class Validation:
    """The validation split on the host: its raw fields, read once and kept at a fixed random
    subset of `points` of every sample's points (or all), the items it scores (every sample, or
    every (sample, snapshot, next snapshot) of a time-dependent task), and with a cache its
    codes."""

    def __init__(self, dataset, readers: Readers, batch_size: int, points: int | None,
                 codes, configs: dict):
        self.dataset, self.codes, self.configs = dataset, codes, configs
        self.pairing = dataset.time
        M = len(dataset)
        batches = [np.arange(s, min(s + batch_size, M)) for s in range(0, M, batch_size)]
        S = 1 if (self.pairing is None) else self.pairing.steps + 1
        self.N, self.points, xs, us_inp, us_out = None, None, [], [], []
        # NOTE: Every batch is cut down to the scored points as it arrives, so that the host never
        # holds the whole validation split on all its points
        for b, (x, u_inp, u_out) in zip(batches, readers.map(
                [caching.snapshot_job(dataset, b) for b in batches])):
            x = x.reshape(len(b), S, *x.shape[1:])[:, 0]
            u_inp = u_inp.reshape(len(b), S, *u_inp.shape[1:])
            if self.N is None:
                self.N = x.shape[1]
                self.points = caching.subset_points(dataset.pair_keys(np.arange(M)), self.N,
                                                    points)
            if self.points is not None:
                sel = self.points[b]
                x = np.take_along_axis(x, sel[..., None], 1)
                u_inp = np.take_along_axis(u_inp, sel[:, None, :, None], 2)
                if self.pairing is None:
                    u_out = np.take_along_axis(u_out, sel[..., None], 1)
            xs.append(x)
            us_inp.append(u_inp if (self.pairing is not None) else u_inp[:, 0])
            us_out.append(u_out if (self.pairing is None) else u_out[:0])
        self.x, self.u_inp, self.u_out = (np.concatenate(a) for a in (xs, us_inp, us_out))
        if self.pairing is None:
            self.items = [(m, None, None) for m in range(M)]
        else:
            self.items = [(m, s, s + 1) for m in range(M) for s in range(self.pairing.steps)]
        self.size = len(self.items)

    def raw(self, items):
        """The raw inputs, the raw input state (time) and the raw truth of some items."""
        m = np.asarray([i[0] for i in items])
        if self.pairing is None:
            return self.x[m], self.u_inp[m], None, self.u_out[m], None
        s_inp = np.asarray([i[1] for i in items])
        s_out = np.asarray([i[2] for i in items])
        evolving = list(self.dataset.evolving)
        u_inp = self.u_inp[m, s_inp]
        lead = ((s_out - s_inp) * self.pairing.unit_lead_time).astype(np.float32)
        return self.x[m], u_inp, u_inp[..., evolving], self.u_inp[m, s_out][..., evolving], lead

    def batch(self, items, stats: dict) -> dict:
        """The cached validation batch of some items: the input code, the target code with its
        loss weights, the layout at the scored points, the points, the raw input state and the
        raw truth there, and the lead time."""
        x, _, state, truth, lead = self.raw(items)
        m = np.asarray([i[0] for i in items])
        g = self.codes.geometry_rows(m, np.zeros_like(m))
        slots = None if (self.pairing is None) else np.asarray([i[1] for i in items])
        s_inp, f_inp = self.codes.inputs(g, slots, stats)
        s_out = None if (self.pairing is None) else np.asarray([i[2] for i in items])
        s_tgt, f_tgt, w = self.codes.targets(g, stats, self.dataset.evolving, slots, s_out)
        _, layout = self.codes.layout(g)
        points = None if (self.points is None) else self.points[m]
        layout = subset_layout(layout, points, self.N, self.configs['partitions'])
        if points is not None:
            # The extra point of the padding edges (see `at_points`)
            x = np.concatenate([x, x[:, :1]], 1)
            truth, state = (None if (a is None) else np.concatenate(
                [a, np.full_like(a[:, :1], np.nan)], 1) for a in (truth, state))
        batch = {'s_inp': s_inp, 'f_inp': f_inp, 's_tgt': s_tgt, 'f_tgt': f_tgt, 'w': w,
                 'layout': layout, 'x': x, 'truth': truth}
        if self.pairing is not None:
            batch |= {'state': state, 'lead': lead}
        return batch


# ------------------------------------------------------------------------------------------------
# The training


def main(configs: dict | None, output: str, resume: bool = False, workers: int | None = None):
    """Train an operator with a config and write it to the directory `output` (or continue the
    run in `output` with `resume`)."""
    output = Path(output)
    last_dir = output / 'last'
    if resume:
        assert (last_dir / 'metadata.json').exists(), f'no run to resume in {output}'
        with open(last_dir / 'configs.json') as f:
            configs = json.load(f)
    raw_configs = configs
    configs = with_defaults(configs)
    relative_l1 = error_metric(configs)
    workers = default_workers() if (workers is None) else workers
    t_start = time.time()
    rngkey = jax.random.PRNGKey(configs['seed'])
    partitions, batch_size, chunks = configs['partitions'], configs['batch_size'], configs['chunks']
    eval_batch_size, epochs = configs['eval_batch_size'], configs['epochs']
    replicated, sharded = data_parallel()
    devices = jax.device_count()
    assert batch_size % devices == 0, f'batch_size {batch_size} over {devices} devices'

    # Data, backbone, statistics and a fresh operator
    train, validation, test = (make_dataset(configs['data'], s)
                               for s in ('train', 'validation', 'test'))
    pairing = train.time
    marching = configs['marching'] if (pairing is not None) else None
    if pairing is not None:
        assert marching in MARCHINGS, f'a time-dependent task needs "marching", one of {MARCHINGS}'
    evolving = None if (pairing is None) else list(train.evolving)
    backbone = load_backbone(configs)
    readers = Readers(configs['data'], 'train', workers, train)
    if resume:
        with open(last_dir / 'metadata.json') as f:
            stats = {k: np.asarray(v, np.float32) for k, v in json.load(f).items()
                     if k in ('mean_inp', 'std_inp', 'mean_out', 'std_out')}
    else:
        stats = statistics(train, readers, configs['statistics_size'], eval_batch_size, marching)
    timing = None if (pairing is None) else {
        'evolving': evolving,
        'rollout_steps': (pairing.steps, pairing.window_steps, pairing.unit_lead_time)}
    rngkey, subkey = jax.random.split(rngkey)
    operator = build(configs, backbone, train.channels_inp, train.channels_out, stats, subkey,
                     timing)
    mean_out, std_out = np.asarray(stats['mean_out']), np.asarray(stats['std_out'])
    mean_inp, std_inp = np.asarray(stats['mean_inp']), np.asarray(stats['std_inp'])

    # The phases, in functions seen
    n_train = len(train)
    asked = configs['data'].get('training_size')
    if (asked is not None) and (n_train < asked):
        # NOTE: Fewer training samples than asked: more epochs, for the same number of steps
        epochs = round(epochs * asked / n_train)
        log(f'WARNING: the dataset has {n_train} training samples (< {asked}): {epochs} epochs '
            f'instead of {configs["epochs"]}')
    warmup, cooldown = configs['warmup'], configs['cooldown']
    phases = {
        'warmup': Phase('warmup', warmup['batch_size'] or batch_size, configs['loss']),
        'main': Phase('main', batch_size, configs['loss']),
        'cooldown': Phase('cooldown', cooldown['batch_size'] or batch_size, cooldown['loss']),
    }
    cooldown_epochs = max(1, round(cooldown['fraction'] * epochs)) if cooldown['fraction'] else 0
    total = epochs * n_train
    cooldown_start = total - cooldown_epochs * n_train
    for phase in phases.values():
        assert phase.loss in ('latent', 'physical'), phase
        assert n_train % phase.batch_size == 0, (
            f'the training split ({n_train}) must be divisible by the {phase.name} batch size '
            f'{phase.batch_size}')
        assert phase.batch_size % devices == 0, f'{phase.name} batch over {devices} devices'
    assert warmup['functions'] % phases['warmup'].batch_size == 0
    assert warmup['functions'] % batch_size == 0, 'the warmup must end on a whole main batch'
    assert warmup['functions'] <= cooldown_start, 'the warmup must end before the cooldown'
    assert (cooldown_epochs == 0) or (cooldown_epochs < epochs), 'the cooldown is the whole run'

    def phase_at(seen: int) -> Phase:
        if seen < warmup['functions']:
            return phases['warmup']
        return phases['cooldown'] if (cooldown_epochs and seen >= cooldown_start) \
            else phases['main']

    warmup_steps = warmup['functions'] // phases['warmup'].batch_size
    main_steps = (cooldown_start - warmup['functions']) // batch_size
    cooldown_steps = (total - cooldown_start) // phases['cooldown'].batch_size
    lr = schedule(configs['optimization'], warmup_steps + main_steps, warmup_steps)

    def steps_at(seen_at: int) -> int:
        """The optimizer steps taken before `seen_at` functions."""
        w = warmup['functions']
        if seen_at <= w:
            return seen_at // phases['warmup'].batch_size
        if seen_at <= cooldown_start:
            return warmup_steps + (seen_at - w) // batch_size
        cooled = (seen_at - cooldown_start) // phases['cooldown'].batch_size
        return warmup_steps + main_steps + cooled

    tx = optimizer(configs['optimization'], warmup_steps + main_steps, warmup_steps)
    opt_state = tx.init(eqx.filter(operator.processor, eqx.is_array))

    # The cache, of the training split and the validation
    cached = caching.settings(configs) is not None
    physical_points = configs['physical_space_size']
    if not cached:
        assert physical_points is None and configs['validation_space_size'] is None, (
            'physical_space_size and validation_space_size subsample the cached codes: they '
            'need a cache')
    if chunks > 1:
        assert physical_points is None and configs['validation_space_size'] is None, (
            'a chunked encoding decodes every point: physical_space_size and '
            'validation_space_size must be null with chunks > 1')

    def count(tree):
        return sum(a.size for a in jax.tree.leaves(eqx.filter(tree, eqx.is_array))) / 1e6

    log(f'Backbone {configs["backbone"]!r}: {count(backbone):.2f}M parameters (frozen) | '
        f'processor: {count(operator.processor):.2f}M parameters | {devices} device(s), '
        f'{workers} workers')
    log(f'Data: {len(train)} train, {len(validation)} validation, {len(test)} test | '
        f'channels {train.channels_inp} -> {train.channels_out} | {partitions} partitions'
        + (f' in {chunks} chunks' if chunks > 1 else ''))
    if pairing is not None:
        log(f'Time: {pairing} | marching {marching!r} | rollout in the '
            + ('latent space' if marching == 'output' else 'physical space'))
    log(f'Phases: warmup {warmup["functions"]} functions @ {phases["warmup"].batch_size} '
        f'({warmup_steps} steps) | main @ {batch_size} ({main_steps} steps, {configs["loss"]}) | '
        + (f'cooldown {cooldown_epochs} epochs @ {phases["cooldown"].batch_size} '
           f'({cooldown_steps} steps, {cooldown["loss"]})' if cooldown_epochs else 'no cooldown'))
    codes = caching.ensure(configs, {'train': train, 'validation': validation}, backbone, workers,
                           log) if cached else {}

    # The validation
    val_readers = Readers(configs['data'], 'validation', workers, validation)
    held = Validation(validation, val_readers, eval_batch_size, configs['validation_space_size'],
                      codes.get('validation'), configs)
    val_readers.close()
    log(f'Validation: {held.size} items at '
        + (f'{configs["validation_space_size"]} of ' if configs['validation_space_size'] else '')
        + f'{held.N} points')

    def to_state(u_state, y, lead):
        return y if (marching is None) else ADVANCE[marching](u_state, y, lead[:, None, None])

    @eqx.filter_jit
    def validate(operator: Operator, batch, floor: bool):
        batch = caching.widen(batch)
        lead = batch.get('lead')
        if floor:
            y = operator.backbone.decode(batch['s_tgt'], batch['f_tgt'], batch['x'],
                                         batch['layout']) * std_out + mean_out
            return relative_l1(batch['truth'], to_state(batch.get('state'), y, lead))
        condition = operator.condition(lead, batch['f_inp'].shape[0])
        s, f = operator.processor(batch['s_inp'], batch['f_inp'], None, condition)
        y = operator.backbone.decode(s, f, batch['x'], batch['layout']) * std_out + mean_out
        embedding, static = latent_terms(s, f, batch['s_tgt'], batch['f_tgt'], batch['w'])
        return relative_l1(batch['truth'], to_state(batch.get('state'), y, lead)), \
            embedding, static

    @eqx.filter_jit
    def reconstruct(backbone, x, u, key):
        return backbone(x, (u - mean_out) / std_out, partitions, key, chunks) * std_out + mean_out

    floors = {}

    def evaluate(operator: Operator) -> dict:
        """The median errors over the validation items: the relative L1 error of the predicted
        state (`error`, which selects the best operator; `error_mean` its mean), the latent terms
        (with a cache), and the reconstruction of the truth by the autoencoder (a floor of the
        operator's error, computed once)."""
        out = {}
        key = jax.random.PRNGKey(0)
        for start in range(0, held.size, eval_batch_size):
            items = held.items[start:start + eval_batch_size]
            if cached:
                batch, real = pad(held.batch(items, stats), devices)
                batch = shard(batch, sharded)
                error, embedding, static = validate(operator, batch, False)
                parts = {'error': error, 'embedding': embedding, 'static': static}
                if not floors:
                    parts['reconstruction'] = validate(operator, batch, True)
            else:
                x, u_inp, state, truth, lead = held.raw(items)
                arrays = (x, u_inp, truth) + (() if lead is None else (state, lead))
                arrays, real = pad(arrays, devices)
                x, u_inp, truth = arrays[:3]
                x, u_inp = shard(x, sharded), shard(u_inp, sharded)
                lead = None if (lead is None) else shard(arrays[4], sharded)
                y = operator(x, u_inp, key, lead)
                parts = {'error': relative_l1(truth, y)}
                if not floors:
                    # The floor of what the processor predicts: the target of the marching,
                    # reconstructed, as a state
                    target = truth if (lead is None) else TARGET[marching](
                        arrays[3], truth, arrays[4][:, None, None])
                    y = reconstruct(backbone, x, shard(target, sharded), key)
                    y = y if (lead is None) else to_state(shard(arrays[3], sharded), y, lead)
                    parts['reconstruction'] = relative_l1(truth, y)
            for k, v in jax.device_get(parts).items():
                out.setdefault(k, []).append(np.asarray(v)[:real])
        out = {k: np.concatenate(v) for k, v in out.items()}
        if 'reconstruction' in out:
            floors['reconstruction'] = float(np.median(out.pop('reconstruction')))
        return {k: float(np.median(v)) for k, v in out.items()} | \
            {'error_mean': float(np.mean(out['error']))} | floors

    # The training batches
    variants = codes['train'].variants if cached else 1

    def draw(indices, epoch):
        """The pairs (time) and the variants of the training samples `indices` at an epoch."""
        pairs = None if (pairing is None) else train.pairs(indices, epoch)
        with np.errstate(over='ignore'):
            h = _splitmix64(np.asarray(indices, np.uint64) + np.uint64(epoch + 7) * _GOLDEN)
        return pairs, (h % np.uint64(variants)).astype(np.int64)

    def targets(u_inp, u_out, pairs):
        """The raw targets of the marching (or the outputs), normalized."""
        if pairing is not None:
            lead = pairs[2][:, None, None]
            u_out = TARGET[marching](u_inp[..., evolving], u_out, lead)
        return ((u_out - mean_out) / std_out).astype(np.float32)

    def read(indices, pairs):
        return readers.submit(indices, None if pairs is None else pairs[:2]).result()

    def cached_batch(indices, epoch, loss):
        """A training batch from the cached codes: the input code and, for the latent loss, the
        target code with its loss weights, or for the physical loss, the layout, the points and
        the normalized targets there (read by the readers)."""
        pairs, v = draw(indices, epoch)
        c = codes['train']
        g = c.geometry_rows(indices, v)
        slots = None if (pairs is None) else pairs[0]
        s_inp, f_inp = c.inputs(g, slots, stats)
        batch = {'s_inp': s_inp, 'f_inp': f_inp}
        if pairs is not None:
            batch['lead'] = pairs[2]
        if loss == 'latent':
            s_tgt, f_tgt, w = c.targets(g, stats, evolving, slots,
                                        None if pairs is None else pairs[1])
            return batch | {'s_tgt': s_tgt, 'f_tgt': f_tgt, 'w': w}
        x, u_inp, u_out = read(indices, pairs)
        _, layout = c.layout(g)
        N = x.shape[1]
        points = caching.subset_points(train.pair_keys(indices), N, physical_points)
        x, u = at_points(x, targets(u_inp, u_out, pairs), points)
        return batch | {'layout': subset_layout(layout, points, N, partitions), 'x': x,
                        'u_tgt': u}

    def raw_batch(indices, epoch):
        """A raw training batch: the points, the normalized inputs and targets, the lead time."""
        pairs, _ = draw(indices, epoch)
        x, u_inp, u_out = read(indices, pairs)
        batch = {'x': x, 'u_inp': ((u_inp - mean_inp) / std_inp).astype(np.float32),
                 'u_tgt': targets(u_inp, u_out, pairs)}
        if pairs is not None:
            batch['lead'] = pairs[2]
        return batch

    # NOTE: The encoder is compiled apart from the processor (see `Operator.__call__`)
    @eqx.filter_jit
    def encode(backbone, batch, rngkey, latent: bool):
        """The code of a raw batch on fresh random partitions; for the latent loss with the code
        of the targets on the same partitions (as channels of one function) and its weights."""
        x, u_inp, u_tgt = batch['x'], batch['u_inp'], batch['u_tgt']
        c = u_inp.shape[-1]
        u = jnp.concatenate([u_inp, u_tgt], axis=-1) if latent else u_inp
        layout, s, f = backbone.encode(x, u, partitions, rngkey, chunks)
        out = {'s_inp': (s[0], s[1], s[2][..., :c], s[3][..., :c]), 'f_inp': f[..., :c, :]}
        if 'lead' in batch:
            out['lead'] = batch['lead']
        if not latent:
            return out | {'layout': layout, 'x': x, 'u_tgt': u_tgt}
        s_tgt = (s[0], s[1], s[2][..., c:], s[3][..., c:])
        w = loss_weights(backbone, s_tgt, x, u_tgt, layout)
        return out | {'s_tgt': s_tgt, 'f_tgt': f[..., c:, :], 'w': w}

    def make_step(loss: str):
        """The jitted training step of a loss."""
        static_weight = configs['static_loss_weight']

        @eqx.filter_jit(donate='all-except-first')
        def train_step(backbone, processor, opt_state, batch, rngkey):
            processor, opt_state = eqx.filter_shard((processor, opt_state), replicated)
            batch = caching.widen(eqx.filter_shard(batch, sharded))
            condition = None if (pairing is None) else batch['lead'][:, None]

            def loss_fn(processor):
                s, f = processor(batch['s_inp'], batch['f_inp'], rngkey, condition)
                if loss == 'latent':
                    return jnp.mean(latent_loss(s, f, batch['s_tgt'], batch['f_tgt'], batch['w'],
                                                static_weight))
                u = backbone.decode(s, f, batch['x'], batch['layout'])
                return jnp.mean(relative_l1(batch['u_tgt'], u))

            value, grads = eqx.filter_value_and_grad(loss_fn)(processor)
            updates, opt_state = tx.update(grads, opt_state, eqx.filter(processor, eqx.is_array))
            processor = eqx.apply_updates(processor, updates)
            processor, opt_state = eqx.filter_shard((processor, opt_state), replicated)
            return processor, opt_state, value

        return train_step

    # The training state, fresh or resumed
    best, best_seen, seen = np.inf, 0, 0
    if resume:
        with open(last_dir / 'processor.eqx', 'rb') as f:
            operator = eqx.tree_at(lambda o: o.processor, operator,
                                   eqx.tree_deserialise_leaves(f, operator.processor))
        with open(last_dir / 'opt_state.eqx', 'rb') as f:
            opt_state = eqx.tree_deserialise_leaves(f, opt_state)
        with open(last_dir / 'metadata.json') as f:
            state = json.load(f)['state']
        seen, best, best_seen = state['seen'], state['best'], state['best_seen']
        rngkey = jnp.asarray(state['rngkey'], jnp.uint32)
        log(f'Resumed from {last_dir} at {seen} functions (best validation error '
            f'{100 * best:.2f}%)')
    else:
        shutil.rmtree(output, ignore_errors=True)
        output.mkdir(parents=True)
    processor = eqx.filter_shard(operator.processor, replicated)
    opt_state = eqx.filter_shard(opt_state, replicated)

    # The batches of the steps, built ahead by threads
    def build_batch(indices, epoch, mode):
        return cached_batch(indices, epoch, mode) if cached else raw_batch(indices, epoch)

    prefetchers = {mode: Prefetcher(lambda i, e, m=mode: build_batch(i, e, m), sharded, workers)
                   for mode in ('latent', 'physical')}
    ahead = max(2, -(-workers // devices))
    permutations = {}

    def indices_at(seen_at: int, size: int):
        epoch, offset = divmod(seen_at, n_train)
        if epoch not in permutations:
            key = jax.random.fold_in(jax.random.PRNGKey(configs['seed'] + 1), epoch)
            permutations[epoch] = np.asarray(jax.random.permutation(key, n_train))
            for e in [e for e in permutations if e < epoch - 1]:
                permutations.pop(e)
        return permutations[epoch][offset:offset + size], epoch

    def batch_at(seen_at: int, phase: Phase):
        prefetcher = prefetchers[phase.loss]
        for k in range(1, ahead):
            later = seen_at + k * phase.batch_size
            if (later < total) and (phase_at(later) is phase):
                prefetcher.submit(later, *indices_at(later, phase.batch_size))
        return prefetcher.get(seen_at, *indices_at(seen_at, phase.batch_size))

    steps = {}
    writer = ThreadPoolExecutor(max_workers=1)
    writing = None
    per_eval = configs['eval_every'] * n_train
    losses = []
    t_phase = time.time()
    while True:
        phase = phase_at(min(seen, total - 1))
        if (seen % per_eval == 0) or (seen in (cooldown_start, total)):
            # Evaluate, and write the best operator and the training state
            operator = eqx.tree_at(lambda o: o.processor, operator, processor)
            t_eval = time.time()
            metrics = evaluate(operator)
            improved = metrics['error'] < best
            if improved:
                best, best_seen = metrics['error'], seen
            epoch = seen / n_train
            # The mean training loss since the last evaluation; none before the first step (or right after a resume)
            loss = f'{float(jnp.mean(jnp.stack(losses))):.4f}' if losses else '-'
            losses = []
            state = {'seen': seen, 'best': best, 'best_seen': best_seen,
                     'rngkey': np.asarray(rngkey).tolist()}
            host = jax.device_get((operator, opt_state))
            if writing is not None:
                writing.result()
            writing = writer.submit(write_state, output, last_dir, host, raw_configs,
                                    {'epoch': epoch, 'functions': seen, 'validation': metrics},
                                    state, improved)
            message = (f'{phase.name.upper():8s} epoch {epoch:7.2f} | functions {seen}/{total} | '
                       f'loss {loss} | validation error {100 * metrics["error"]:.2f}%'
                       + ('*' if improved else ' ')
                       + f' (reconstruction {100 * metrics["reconstruction"]:.2f}%)')
            if 'embedding' in metrics:
                message += f' | latent {metrics["embedding"]:.3f}/{metrics["static"]:.3f}'
            message += (f' | lr {float(lr(steps_at(seen))):.1e}'
                        f' | {time.time() - t_phase:.0f}s (+{time.time() - t_eval:.0f}s eval)')
            log(message)
            t_phase = time.time()
        if seen >= total:
            break

        # One step
        if phase.loss not in steps:
            steps[phase.loss] = make_step(phase.loss)
        rngkey, k_encode, k_step = jax.random.split(rngkey, 3)
        batch = batch_at(seen, phase)
        if not cached:
            batch = encode(backbone, batch, k_encode, phase.loss == 'latent')
        processor, opt_state, value = steps[phase.loss](backbone, processor, opt_state, batch,
                                                        k_step)
        losses.append(value)
        seen += phase.batch_size

    if writing is not None:
        writing.result()
    writer.shutdown()
    for prefetcher in prefetchers.values():
        prefetcher.close()
    readers.close()
    log(f'Best validation error {100 * best:.2f}% at {best_seen} functions | '
        f'{time.time() - t_start:.0f}s')

    # Test the best operator
    metrics = test_operator(load(output), configs, workers)
    with open(output / 'metadata.json') as f:
        metadata = json.load(f)
    with open(output / 'metadata.json', 'w') as f:
        json.dump(metadata | {'test': metrics}, f, indent=2)
    log(f'Test error {100 * metrics["error"]:.2f}% '
        f'(reconstruction {100 * metrics["reconstruction"]:.2f}%) | operator in {output}')


def write_state(output: Path, last_dir: Path, host, configs: dict, metadata: dict, state: dict,
                improved: bool):
    """Write the training state to `last/` (atomically: a new directory replaces the old one)
    and, when it improved, the operator to `output`."""
    operator, opt_state = host
    if improved:
        save(output, operator, configs, metadata)
    tmp = last_dir.with_name('last.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    save(tmp, operator, configs, metadata | {'state': state})
    with open(tmp / 'opt_state.eqx', 'wb') as f:
        eqx.tree_serialise_leaves(f, opt_state)
    shutil.rmtree(last_dir, ignore_errors=True)
    tmp.rename(last_dir)


def test_operator(operator: Operator, configs: dict, workers: int | None = None) -> dict:
    """The median relative L1 errors of an operator over the test split (and the mean), and of
    the autoencoder's reconstructions of the truth (a floor). A time-dependent operator rolls the
    first snapshot out to the last, `time.inference_window` per application (in the latent space
    under `output` marching), and is scored on the last."""
    relative_l1 = error_metric(configs)
    configs = with_defaults(configs)
    test = make_dataset(configs['data'], 'test')
    readers = Readers(configs['data'], 'test', workers or 0, test)
    replicated, sharded = data_parallel()
    devices = jax.device_count()
    B, key = configs['eval_batch_size'], jax.random.PRNGKey(0)
    pairing = test.time
    mean_out, std_out = operator.mean_out, operator.std_out

    @eqx.filter_jit
    def reconstruct(backbone, x, u):
        return backbone(x, (u - mean_out) / std_out, operator.partitions, key,
                        operator.chunks) * std_out + mean_out

    errors, floors = [], []
    batches = [np.arange(s, min(s + B, len(test))) for s in range(0, len(test), B)]
    if pairing is None:
        jobs = [(b, None) for b in batches]
    else:
        jobs = [(b, (np.full(len(b), 0), np.full(len(b), pairing.steps))) for b in batches]
    for x, u_inp, u_out in readers.map(jobs):
        (x, u_inp, u_out), real = pad((x, u_inp, u_out), devices)
        x, u_inp = shard(x, sharded), shard(u_inp, sharded)
        y = operator(x, u_inp, key) if (pairing is None) else operator.rollout(x, u_inp)
        errors.append(np.asarray(relative_l1(u_out, y))[:real])
        floors.append(np.asarray(relative_l1(u_out, reconstruct(operator.backbone, x, u_out)))[
            :real])
    readers.close()
    errors, floors = np.concatenate(errors), np.concatenate(floors)
    return {'error': float(np.median(errors)), 'error_mean': float(np.mean(errors)),
            'reconstruction': float(np.median(floors))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', help='the training config (a JSON file)')
    parser.add_argument('--output', required=True,
                        help='the directory to write the trained operator to')
    parser.add_argument('--resume', action='store_true',
                        help='continue the run in --output from its last evaluation')
    parser.add_argument('--workers', type=int, default=None,
                        help='the reader processes and batch threads (default: the CPUs)')
    args = parser.parse_args()
    assert args.resume or args.config, '--config is needed for a new run'
    configs = None
    if not args.resume:
        with open(args.config) as f:
            configs = json.load(f)
    main(configs, args.output, args.resume, args.workers)
