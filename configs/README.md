# Downstream configs

A config is one JSON file that holds everything needed to train one operator. It names the frozen backbone, the data,
the processor and the optimization. Configs are self-contained: none refers to another, and nothing is read from
anywhere else. Train with

```bash
python -m daedalus.downstream.train --config configs/<name>.json --output runs/<name> [--workers 16]
python -m daedalus.downstream.train --output runs/<name> --resume   # continue an interrupted run
```

The config is copied into the output directory as `configs.json`, and `daedalus.downstream.load('runs/<name>')` rebuilds
the operator from it. `--workers` is the number of reader processes and batch threads (by default, the CPUs of the
machine). Every evaluation also writes the training state to `runs/<name>/last/`, which `--resume` continues from.

Three configs are tracked:

| Config | Task |
|---|---|
| [`template.json`](template.json) | A dummy screened-Poisson task generated on the fly by `TemplateDataset`. It needs no download and is a quick end-to-end check. |
| [`ns-gauss.json`](ns-gauss.json) | Incompressible Navier–Stokes with Gaussian initial vortices, from the [RIGNO datasets](https://zenodo.org/records/15397980), as a time-dependent task: a processor conditioned on the lead time learns every step between snapshots 0 and 14 (all2all pairs), and the test rolls snapshot 0 out to snapshot 14 in the latent space. |
| [`ns-gauss-static.json`](ns-gauss-static.json) | The same data as a static task: the velocity at snapshot 0 mapped to the velocity at snapshot 14 in one jump. |

## Top level

The examples are the values of `ns-gauss.json` (`ns-gauss-static.json` differs only by having no `time` block and no
`marching`).

| Key | Example | Meaning |
|---|---|---|
| `backbone` | `"med"` | The frozen autoencoder. Either a shipped checkpoint (`"med"` or `"sml"`) or the path of a checkpoint directory. `med` is more accurate; `sml` is faster and lighter. |
| `backbone_checkpointing` | `true` | Gradient checkpointing of the units of the frozen encoder and decoder: a backward pass through them keeps only the input of every unit and recomputes its activations. It saves much memory with the `"physical"` loss, whose gradient flows through the decoder, at the cost of about one more forward pass of the decoder, and gives the same results. It does nothing for the `"latent"` loss, which never differentiates through the backbone. |
| `partitions` | `512` | The number of partitions P that every sample is split into. It is also the number of tokens of the processor. More partitions give a lower reconstruction error, and more tokens. Must be divisible by `processor.members * processor.windows`. |
| `chunks` | `1` | The number of chunks every cloud is encoded and decoded in, one after the other: the points are cut into `chunks` equal runs along a space-filling curve, and every run is partitioned into `partitions / chunks` partitions and encoded on its own. The memory of the encoder is then that of one run, so clouds of millions of points fit; `1` encodes every cloud whole. The number of points and `partitions` must be divisible by it. |
| `loss` | `"latent"` | The loss of the warmup and the main phase. `"latent"` compares the predicted code with the code of the target outputs; the decoder is not run in training, so it is cheaper. `"physical"` uses the relative L1 error of the decoded prediction. |
| `marching` | `"output"` | Only for a time-dependent task (a `time` block in `data`), what the processor predicts: `"output"` the next state, `"residual"` its change u(t + τ) − u(t), `"derivative"` the change per unit of normalized time, (u(t + τ) − u(t)) / τ. Only `"output"` rolls out in the latent space; the others decode, add and encode at every application of a rollout. |
| `static_loss_weight` | `0.5` | Only for the latent loss. The weight of the error of the value frames (the shift and scale of every partition's values) relative to the error of the embeddings. |
| `epochs` | `100` | The number of passes over the training split (a time-dependent task draws one pair per sample per epoch). |
| `batch_size` | `128` | The number of samples per training step of the main phase. It must divide `training_size` (and, with several GPUs, be divisible by their number: every batch is split over them). |
| `eval_batch_size` | `256` | The number of samples per batch during validation and testing. It affects only memory and speed. |
| `seed` | `0` | Seeds the initialization, the order of the training samples and the random partitions. |
| `eval_every` | `1` | The validation runs every `eval_every` epochs (and at the start of the cooldown and after the last); the best operator is chosen among these evaluations. Raise it when the validation is expensive. |
| `warmup` | `{"functions": 8192, "batch_size": 8}` | The first phase: `functions` samples (or pairs) in batches of `batch_size`. The learning rate rises linearly over it from zero, and the small batches take many small steps while the processor is far off. `functions` must be a multiple of both batch sizes; `0` skips it. |
| `cooldown` | `{"fraction": 0.1, "batch_size": null, "loss": "physical"}` | The last phase: the last `fraction` of the epochs (at least one; `0` skips it), in batches of `batch_size` (`null`: the main one), on its own `loss`. The physical loss there fine-tunes the processor on the decoded error, which the latent loss only estimates. With a cache it decodes the cached codes, at the points the readers read the targets at. |
| `physical_space_size` | `null` | With a cache: a physical loss decodes only this many fixed random points of every sample (`null`: all of them), which cuts the memory and the time of the decoder. Needs `chunks` 1. |
| `validation_space_size` | `null` | With a cache: the validation is scored at this many fixed random points of every sample (`null`: all of them). Needs `chunks` 1. |
| `cache` | see below | The cache of the codes of the training split, or `null` to encode every batch at every step. |
| `statistics_size` | *(optional)* | The number of training samples the normalization statistics are computed on; 256 if omitted. |
| `partitioner` | *(optional)* | Overrides the backbone's partitioner, e.g. `{"aggregation": "mean"}` for k-means instead of k-mids. Its keys are `aggregation` (`"midrange"` or `"mean"`), `iterations`, `overlap`, `subsample` (fit the clustering on a random 1 / `subsample` of the points, for large clouds) and `lloyd` (`"local"` or `"first_exact"`, a first Lloyd iteration among all the centres); see `daedalus.load`. Omit it to keep the checkpoint's settings. |

## `cache`

With a frozen backbone, the code of a sample never changes, so the training split can be encoded **once** and the
training steps can read the codes from disk instead of encoding every batch. A latent step then runs the processor and
the loss alone: its cost no longer depends on the number of points, and an epoch is typically many times faster. A
physical step (the cooldown) decodes the cached codes at the points the reader processes read its targets at. The
validation split is cached too, so an evaluation runs the processor and the decoder alone. The caches are built at the
start of the first training that needs them (or ahead of time with
`python -m daedalus.downstream.cache --config configs/<name>.json`), and reused by every later training with the same
data, backbone, partitioning and storage. They do not depend on the normalization statistics: the codes are stored in
the raw units of the data and normalized as they are read. `"cache": null` encodes every batch at every step instead.

| Key | Example | Meaning |
|---|---|---|
| `directory` | `".cache"` | Where the caches are written, one subdirectory per signature of what the codes depend on. Relative to the directory you run from, or absolute. Delete a subdirectory to free its space. A lock file next to it makes concurrent runs of one config wait for one build. |
| `variants` | `1` | The number of random partitionings every training sample is encoded on. A step reads one of them at random, an augmentation like the fresh partitions of every step of an uncached training. The cache and its build time grow linearly with it. |
| `dtype` | `"float16"` | The storage of the embeddings: `"float32"`, `"float16"`, or an 8-bit float `"e<E>m<M>"` (`"e4m3"`, `"e5m2"`, ..., `"e0m7"` fixed point; a sign, E exponent and M mantissa bits, the range fitted to the embeddings), which halves the cache again. float16 embeddings go to the devices as they are stored and are widened there. |
| `frame_bits` | `16` | The bits of the uniform codes the value frames (shift and log scale) are stored in, per channel over its range in the split; `null` stores them in float32. |
| `weight_bits` | `8` | The bits of the codes of the weights of the latent loss (uniform in their logarithm); `null` stores them in float32. |
| `codebook` | `null` | Store the embeddings as the indices of a product codebook instead: `{"group": 8, "bits": 8, "fit_size": 4096, "escape_degrees": 5}` cuts every embedding into groups of `group` dimensions and stores each as the index of its nearest of 2^`bits` centres (a K-means per channel and group, fitted on `fit_size` training rows); an embedding more than `escape_degrees` off its code is kept as well, in `dtype`. A 64-dimensional embedding then takes 8 bytes. |
| `batch_size` | `32` | The number of (sample, channel) encodings per call while the caches are built, which bounds the memory of the build. Lower it for large samples. |
| `stage` | `null` | A directory on a disk local to the devices (e.g. the node-local scratch of a cluster): the run copies the caches it reads there before it trains, in parallel threads, and reads them from there (see the practical notes of the main README). |

The size of a cache is about `training_size * variants * partitions * C * d` bytes for the embeddings in float16 (half
of it in an 8-bit float), with C the channels encoded per sample and d the latent dimension (64 for `med`, 8 for
`sml`), and a few bytes per partition and channel for the frames and the weights. A time-dependent task encodes the
input channels at every snapshot (and, with `residual` or `derivative` marching, the target of every pair of the
training window). For `ns-gauss.json`, 1024 samples x 8 snapshots x 2 channels x 512 partitions x 64 x 2 bytes, about
1.1 GB; for `ns-gauss-static.json`, 1024 x 4 channels (2 inputs, 2 outputs) x 512 x 64 x 2 bytes, about 270 MB.

## `data`

The `loader` key selects the data loader. It is either a registered name (`"grid"`, `"cloud"` or `"template"`) or the
import path of your own class, `"my_package.my_module:MyDataset"`. **Every other key in this block is passed to the
loader's constructor as a keyword argument.** So the valid keys depend on the loader; an unknown key raises an error.

Keys of every loader:

| Key | Meaning |
|---|---|
| `training_size` | The number of training samples. |
| `validation_size` | The number of validation samples. The best epoch is selected on these. |
| `test_size` | The number of test samples, scored once at the end. |

The file loaders (`grid` and `cloud`) take the test set from the first `test_size` rows of the file, the validation set
from the next `validation_size` rows, and the training set from up to `training_size` of the remaining rows. They also
take these keys:

| Key | Example | Meaning |
|---|---|---|
| `path` | `"data/NS-Gauss.nc"` | The HDF5 or netCDF4 file. It is relative to the directory you run from, or absolute. |
| `inputs` | `[["u", 0], ["u", 1]]` | The input channels. Each is a variable name, or `[name, component]` for a variable with a last axis of components. |
| `outputs` | `[["u", 0], ["u", 1]]` | The output channels, in the same format. |
| `input_time_index` | `0` | The snapshot the inputs are read at. Negative values count from the end. Variables without a time axis ignore it. |
| `output_time_index` | `14` | The snapshot the outputs are read at. |
| `space_size` | `16384` | The number of points kept per sample: a fixed random subset. `null` keeps every point. |
| `time` | see below | A time-dependent task over the snapshots from `input_time_index` to `output_time_index` (see below), or `null` to map the one to the other. |

### `time`

With a `time` block, the task is the evolution of the state from `input_time_index` to `output_time_index`. Every
output channel must also be an input channel (the state it steps); the inputs without a time axis are static fields,
carried through the rollouts. The processor is conditioned on the lead time, normalized by the span, and every epoch
draws one (input snapshot, output snapshot) pair per sample at every lead time up to the training window (the all2all
training of RIGNO), so that it learns a time-continuous operator.

| Key | Example | Meaning |
|---|---|---|
| `training_window` | `14` | The largest lead time of a training pair, in snapshots; the span admits the direct jump. |
| `downsample_factor` | `2` | Only every `downsample_factor`-th snapshot is used; it must divide the span and the windows. |
| `inference_window` | `8` | The lead time of one application in the test's rollout from the first snapshot to the last, in snapshots. |

The validation predicts every next snapshot of the validation samples; the test rolls the first one out to the last.

The file layouts each loader expects are described in the docstrings of `GridDataset` and `CloudDataset` in
[`daedalus/downstream/data.py`](../daedalus/downstream/data.py).

The `template` loader also takes these keys:

| Key | Example | Meaning |
|---|---|---|
| `dim` | `2` | The spatial dimension of the points, 2 or 3. |
| `space_size` | `1024` | The number of random points per sample. |
| `modes` | `8` | The number of Fourier modes of the input. |
| `frequency` | `3` | The largest integer wave number of a mode. |
| `seed` | `0` | The seed of the samples. |
| `time` | `null` | A time-dependent task (see above): the heat equation from the input, over `snapshots` snapshots `dt` apart. |

## `processor`

These are the arguments of `daedalus.Processor`; see its docstring for the architecture. The processor is a transformer
with one token per partition, or one token per `members` partitions.

| Key | Example | Meaning |
|---|---|---|
| `attention_width` | `512` | The width of a token. Must be divisible by `attention_heads` and by `members`. |
| `attention_heads` | `8` | The number of attention heads. |
| `hidden_layers` | `1` | The number of hidden layers of the feed-forward network in every unit. |
| `hidden_dimension_multiplier` | `1` | The width of those hidden layers, as a multiple of `attention_width`. |
| `units` | `2` | The number of distinct units (attention followed by a feed-forward network) in a block. |
| `repeats` | `4` | How many times each unit is applied in a row, with the same weights. |
| `blocks` | `1` | How many times the whole block is applied, with shared weights. The depth is `units * repeats * blocks` unit applications. |
| `windows` | `1` | The number of random attention windows; `1` is full self-attention. Use more windows for many partitions. |
| `members` | `1` | The number of partitions merged into one token along a space-filling curve; `1` gives one token per partition. |
| `mixed_precision` | `true` | Runs the matmuls in bfloat16. GPUs older than Ampere emulate bfloat16, so `false` may be faster on them. |
| `attention_backend` | `"cudnn"` | The implementation of `jax.nn.dot_product_attention`. `"cudnn"` is FlashAttention through cuDNN: it never stores the attention matrix, so the memory of the attention grows linearly with the number of tokens instead of quadratically, and it is the fastest. **It needs an NVIDIA GPU of the Ampere generation or newer** (compute capability 8.0 or higher: A100, RTX 30xx, RTX A-series, L4/L40, RTX 40xx, H100, ...); on older GPUs and on CPUs it fails, so set `"xla"` (or `null`, which lets JAX choose) there. Without FlashAttention, the attention matrix of every head is stored, `batch_size * attention_heads * (partitions / members / windows)^2` numbers, which bounds the number of partitions: use `windows` or `members` to bring it down. |
| `checkpointing` | `true` | Gradient checkpointing: recompute the activations of every unit in the backward pass instead of storing them. It saves memory for a deeper or wider processor or more partitions, at the cost of about one more forward pass, and gives the same results. |

## `optimization`

The optimizer is AdamW. The learning rate rises linearly over the warmup phase, follows a cosine decay to
`final_learning_rate` until the last `tail_ratio` of the warmup and the main phase, and holds there through the cooldown.
Gradients are clipped to a global norm of 1, then parameter by parameter relative to the parameter's norm (adaptive
gradient clipping). A step with a non-finite gradient is skipped.

| Key | Example | Meaning |
|---|---|---|
| `learning_rate` | `1e-3` | The peak learning rate, reached at the end of the warmup. |
| `final_learning_rate` | `1e-4` | The learning rate of the tail and the cooldown. |
| `tail_ratio` | `0.1` | The share of the warmup and main steps at the constant final learning rate. |
| `weight_decay` | `1e-4` | The decoupled weight decay. It does not apply to the learned update strengths (`log_alpha*`). |
| `eps` | `1e-4` | The epsilon of Adam's denominator. |
| `relative_gradient_clipping` | `0.1` | The largest gradient norm of a parameter, relative to the norm of the parameter. |
| `loss_exclude_percentile` | `0` | Leave out the points where the magnitude of the truth is in its top `loss_exclude_percentile` percent (per sample and channel) from the relative L1 error: of the physical loss and of every reported error (the latent loss is unchanged). For targets with a few extreme values. |

## Good to know

- The values are normalized for you: every channel is shifted and scaled by its mean and standard deviation over (up to)
  256 training samples. These statistics are stored with the operator. For a time-dependent task, the inputs are
  measured over every snapshot, and the outputs are the targets of the marching (the changes, for `residual` and
  `derivative`).
- The reported errors are relative L1 errors of the de-normalized values, averaged over the channels, and their median
  over the samples (the mean is stored next to it in `metadata.json`); the best operator is selected by the median of
  the validation. The reconstruction error printed next to them is how well the frozen autoencoder alone reproduces the
  targets. It is a floor for the operator's error: if it is high, use more `partitions` or the `med` backbone.
- The best operator by validation error is written to the output directory after every improving epoch. The test score
  is added to its `metadata.json` at the end.
- An output directory is overwritten if it already exists, unless the run is resumed with `--resume`.
