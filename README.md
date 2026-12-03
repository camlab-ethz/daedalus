<p align="center">
  <a href="https://daedalus.ethz.ch/"><img src="assets/logo.png" alt="Daedalus logo" width="140"/></a>
</p>

<h1 align="center">Daedalus</h1>

<h3 align="center"><a href="https://arxiv.org/abs/2611.05735">Self-Supervised Learning of Universal Latent Spaces for Operator Learning</a></h3>

<p align="center">
  Sepehr Mousavi<sup>1,3</sup> &nbsp;·&nbsp; Levi Lingsch<sup>2,3</sup> &nbsp;·&nbsp; Siddhartha Mishra<sup>2,3</sup> &nbsp;·&nbsp; Laura De Lorenzis<sup>1,3</sup>
  <br/>
  <sub><sup>1</sup>Department of Mechanical and Process Engineering, ETH Zurich &nbsp;&nbsp; <sup>2</sup>Seminar for Applied Mathematics, ETH Zurich &nbsp;&nbsp; <sup>3</sup>ETH AI Center</sub>
</p>

<p align="center">
  <img src="assets/logos/eth.webp" height="22" alt="ETH Zurich"/>
  &emsp;&emsp;
  <img src="assets/logos/cmg.webp" height="46" alt="Computational Mechanics Group"/>
  &emsp;&emsp;
  <img src="assets/logos/camlab.webp" height="46" alt="CAMLab"/>
  &emsp;&emsp;
  <img src="assets/logos/ai-center.webp" height="46" alt="ETH AI Center"/>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.05735"><img src="https://img.shields.io/badge/arXiv-2611.05735-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"/></a>
  <a href="https://daedalus.ethz.ch/"><img src="https://img.shields.io/badge/Website-daedalus.ethz.ch-22c55e?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Website"/></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-6366f1?style=for-the-badge&logo=bookstack&logoColor=white" alt="BibTeX"/></a>
  <a href="examples/autoencoding.ipynb"><img src="https://img.shields.io/badge/Try_it-notebook-f59e0b?style=for-the-badge&logo=jupyter&logoColor=white" alt="Notebook"/></a>
</p>

> **TL;DR** &nbsp;We pre-train one functional autoencoder (FAE) on **synthetic functions only**, freeze it, and reuse its
> latent space for every operator. It reconstructs PDE solutions and photographs on geometries it never saw, its latent
> space is interpretable, and operators trained on cached embeddings are **orders of magnitude more efficient to train
> and to infer than state-of-the-art end-to-end models, without losing accuracy**.

<table align="center">
  <tr>
    <td align="center" width="50%"><h1>0</h1>PDE solutions seen in pre-training:<br/>the backbone learns from analytic functions synthesized on the fly</td>
    <td align="center" width="50%"><h1>23 / 28</h1>operator tasks where Daedalus beats<br/>the strongest end-to-end baseline</td>
  </tr>
</table>

## One frozen backbone, any field, any resolution

A field on any point cloud is cut into **P partitions**, every partition is encoded into one embedding in a common local
frame, and the embeddings decode the field back at any points. More partitions give finer detail. The same frozen
weights, with nothing fitted to the field:

<p align="center">
  <img src="assets/reconstruction.png" alt="Reconstructions of a 2D and a 3D field at increasing numbers of partitions, next to the ground truth" width="100%"/>
</p>
<p align="center"><sub>Top: a 2D field on 65,536 random points of a disk. Bottom: a 3D field on 262,144 random points of a ball, cut open. The relative L1 errors are measured at the input points.</sub></p>

## Performance highlights

On one RTX 4090 (24 GB), with variable geometry and the partitioning included. See the
[benchmarks on the website](https://daedalus.ethz.ch/operator-learning.html#performance) for every measurement.

<table>
  <tr><th colspan="2" align="left">Training</th><th colspan="2" align="left">Inference</th></tr>
  <tr>
    <td align="center"><h2>64×</h2></td><td><b>Larger problems.</b> Up to 4.2M points (16K partitions) at a batch of 32: 64 times the largest that the SOTA baseline trains on with variable geometry.</td>
    <td align="center"><h2>1.6B</h2></td><td><b>Model parameters.</b> A 1.6B-parameter processor on 32 dense problems at once; the largest SOTA baseline that fits has 285M.</td>
  </tr>
  <tr>
    <td align="center"><h2>13.6×</h2></td><td><b>Faster on large problems.</b> On the largest problem the SOTA baseline still trains on, and 3 times faster than the SOTA baseline with fixed geometry.</td>
    <td align="center"><h2>537M</h2></td><td><b>Points at once.</b> Chunked encoding and decoding map functions of 537M points in 33.6M partitions.</td>
  </tr>
  <tr>
    <td align="center"><h2>92×</h2></td><td><b>Larger models.</b> On dense problems (262K points, 4K partitions), a 101M-parameter processor: 92 times the largest SOTA baseline that fits.</td>
    <td align="center"><h2>10×</h2></td><td><b>Faster rollouts.</b> A latent rollout advances the state in the latent space and decodes once.</td>
  </tr>
  <tr>
    <td align="center"><h2>4.9×</h2></td><td><b>Faster on large models.</b> At the size of the largest SOTA baseline that fits.</td>
    <td></td><td></td>
  </tr>
</table>

---

This repository ships the **pretrained autoencoders**, the **processor**, and a **minimal pipeline to train operators**
on your own data. It is meant to be installed as a package, added as a submodule, or forked.

- [Installation](#installation)
- [Autoencoding](#autoencoding)
- [Downstream tasks](#downstream-tasks)
  - [Training on the template task](#training-on-the-template-task)
  - [A real dataset: NS-Gauss from RIGNO](#a-real-dataset-ns-gauss-from-rigno)
  - [Writing a data loader](#writing-a-data-loader)
- [Practical notes](#practical-notes)
- [Citation](#citation)


## Installation

Daedalus is written in [JAX](https://docs.jax.dev) and [Equinox](https://docs.kidger.site/equinox/) and needs Python
3.11 or newer (the pinned JAX needs it). The checkpoints ship inside the package, so every way of installing it below
comes with them.

**Clone it and make a virtual environment** (tested setup with the versions pinned in `requirements.txt`):

```bash
git clone <repository-url> daedalus && cd daedalus
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> [!NOTE]
> On a machine without an NVIDIA GPU, replace `jax[cuda12]` by `jax` in `requirements.txt` (or leave out the `cuda`
> extra below). For other accelerators, see the
> [JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

Check the installation with

```bash
python -c "import jax, daedalus; print(jax.devices()); daedalus.load('med')"
```

**Install it as a package** into an existing environment, from a clone or straight from git. The extras are `cuda`
(JAX for NVIDIA GPUs), `downstream` (optax and h5py, for training processors) and `notebooks` (matplotlib and Jupyter):

```bash
pip install -e "/path/to/daedalus[cuda,downstream]"
pip install "daedalus[cuda,downstream] @ git+<repository-url>"
```

**Add it as a submodule** of your project, and install it from there (or put the submodule's directory on your
`PYTHONPATH`):

```bash
git submodule add <repository-url> external/daedalus
pip install -e "external/daedalus[cuda,downstream]"
```

**Fork it** to change the code itself, and install your clone of the fork in editable mode as above.

Then `import daedalus` works anywhere, and `daedalus.load('med')` finds the shipped checkpoint.

## Autoencoding

> [!TIP]
> **Walk through [`examples/autoencoding.ipynb`](examples/autoencoding.ipynb)**: it
> reconstructs a field in 2D, a field in 3D and a function on a curve in 2D space, at a number of partitions you can
> change. Run it yourself with `jupyter notebook examples/autoencoding.ipynb` (needs the `notebooks` extra).

In short:

```python
import jax
import jax.numpy as jnp
import daedalus

model = daedalus.load('med')  # a shipped checkpoint ('med' or 'sml'), or the path of a checkpoint directory

# [B, N, D] coordinates (D = 2 or 3) and [B, N, C] values (C channels)
x = jax.random.uniform(jax.random.PRNGKey(0), (2, 4096, 2), minval=-1, maxval=1)
u = jnp.sin(3 * x[..., :1]) * jnp.cos(2 * x[..., 1:2])
P = 64  # the number of partitions

# Encode: the assignments [B, E, 2] of (point, partition) pairs, and the code: the frames
# s = (xshift [B, P, D], xscale [B, P, D], ushift [B, P, C], uscale [B, P, C]) and the embeddings f [B, P, C, d]
assignments, s, f = model.encode(x, u, P, rngkey=jax.random.PRNGKey(1))
# Decode at the points (or at any points with their own assignments to the same partitions)
u_hat = model.decode(s, f, x, assignments)
# Or both at once
u_hat = model(x, u, P, rngkey=jax.random.PRNGKey(1))
```

How it works:

- **Partitioning** (`model.partition`) clusters the points into `P` partitions, starting from a space-filling curve and
  refined by a few local Lloyd iterations. The partitions overlap: every point belongs to its nearest partition, and
  20% more assignments go to the points nearest to the boundaries of the others. The centre of a cluster is the
  midrange of its points (**k-mids**, the default) or their mean (**k-means**):
  `daedalus.load('med', aggregation='mean')`. The number of iterations and the overlap can be overridden in the same
  way (`iterations=`, `overlap=`), and `lloyd='first_exact'` makes the first iteration search all the centres instead
  of the nearby ones, for thin or holed geometries where a centre can otherwise stay stranded in a gap.
- **Encoding** normalizes every partition on its own: the coordinates by its centre `xshift` and per-axis extent
  `xscale`, and the values by their midrange `ushift` and half-range `uscale` (stored as its logarithm). The encoder
  maps the normalized points to one embedding per partition and channel. Every channel is encoded on its own.
- **Decoding** evaluates every embedding at the normalized coordinates of the points of its partition, un-normalizes
  the values, and averages the partitions of a point with Gaussian partition-of-unity weights.

Notes:

- The checkpoints are 3D models, and a 2D cloud is read as the plane z = 0, so the frames `xshift` and `xscale` are 3D.
- A NaN value marks a point where the function has no value: it keeps its place in the geometry but is not encoded.

Two checkpoints ship with the package. Both are 3D backbones pretrained on the same synthetic functions; they differ in
size:

| | `sml` | `med` |
|---|---|---|
| Latent dimension (embedding per partition and channel) | 8 | 64 |
| Encoder: width of the hidden layers | 64 | 256 |
| Encoder: distinct units × repetitions of the block | 4 × 8 | 16 × 8 |
| Encoder: effective depth (unit applications) | 32 | 128 |
| Decoder: width of the hidden layers | 64 | 128 |
| Decoder: distinct units × repetitions of the block | 4 × 1 | 16 × 1 |
| Decoder: effective depth (unit applications) | 4 | 16 |
| Parameters: encoder / decoder / total | 40K / 61K / **101K** | 2.91M / 0.96M / **3.87M** |
| Checkpoint file | 0.4 MB | 15.6 MB |
| Reconstruction error, the 2D field above at 128 partitions | 5.79% | 1.06% |

The feed-forward networks of all the units have two hidden layers. The encoder's block of distinct units is applied
repeatedly with shared weights, so its effective depth is larger than its number of distinct units. **`med`** is the
accurate default. **`sml`** is about 40 times smaller and faster, and needs more partitions for the same accuracy, which
suits operator learning on large problems.

Every checkpoint directory holds `model.eqx`, the weights, and `configs.json`, the architecture and the default
partitioner settings that `daedalus.load` reads.

## Downstream tasks

A downstream task maps input functions `u_inp` to output functions `u_out` on the same points: a PDE coefficient to
its solution, or a state to a later state. Daedalus learns it in the latent space: the frozen autoencoder encodes
`u_inp`, a trained processor maps its code to the code of `u_out`, and the frozen autoencoder decodes that at the
points.

The **processor** (`daedalus/processor.py`) is a transformer with one token per partition. It reads the frames and the
embedding of every input channel of a partition, and writes the value frame and the embedding of every output
channel; the geometry frame is copied, so the output code decodes on the input's partitions. Its units alternate
windowed self-attention (with rotary embeddings of the partition centres) and feed-forward networks.

**Training** (`daedalus/downstream/train.py`) normalizes every channel by its mean and standard deviation over the
training split, encodes the inputs with the frozen autoencoder, and trains the processor with one of two losses:

- `"latent"`: the error of the predicted code against the code of `u_out` (encoded on the same partitions), weighted to
  estimate the relative L1 error of the decoded prediction. Cheap: nothing is decoded.
- `"physical"`: the relative L1 error of the decoded prediction.

A run has three phases: a **warmup** of small batches, over which the learning rate rises; the **main** phase; and a
**cooldown** over the last epochs, by default on the physical loss, which fine-tunes the processor on the decoded
error that the latent loss only estimates. Every `eval_every` epochs, the relative L1 error of the decoded prediction
is measured on the validation split, next to the reconstruction error of `u_out` by the autoencoder alone (a floor for
the operator's error), and the best operator so far is saved. At the end, it is scored on the test split.

**Time-dependent tasks** (a `time` block in the data, see [`configs/ns-gauss.json`](configs/ns-gauss.json))
learn the evolution of a state. The processor is conditioned on the lead time, and every epoch draws pairs of
snapshots at every lead time up to a window (the all2all training of RIGNO), so it learns a time-continuous operator.
It predicts the next state (`"marching": "output"`), its change (`"residual"`) or its rate of change
(`"derivative"`). A trained operator then **rolls out**: under `output` marching, entirely in the latent space, since
the prediction is itself the code of the next state; the inputs are encoded once, the processor steps the code, and
only the states asked for are decoded:

```python
from daedalus.downstream import load

operator = load('runs/ns-gauss')
u_next = operator(x, u_0, lead_time=1 / 7)   # one application, at a normalized lead time
u_end = operator.rollout(x, u_0)             # snapshot 0 rolled out to the last, decoded once
states = operator.rollout(x, u_0, every_step=True)
```

Features for large problems, all switched in the config:

- **Embedding cache** (`cache`). With the backbone frozen, the code of a sample never changes, so the training and
  the validation splits are encoded **once**, the training split on `variants` random partitionings per sample, and
  written to disk. A latent step then reads the codes and runs the processor and the loss alone, whatever the number
  of points; a physical step decodes the cached codes (on a random subset of the points with `physical_space_size`);
  an evaluation runs the processor and the decoder alone. The codes are stored in the raw units of the data, so the
  cache does not depend on the normalization statistics. They can be compressed: float16 or 8-bit float embeddings,
  or a product codebook, and quantized frames and loss weights (16 and 8 bits by default). The cache is built at the
  start of the first training that needs it, or ahead with `python -m daedalus.downstream.cache --config <config>`,
  and reused by every later training with the same data, backbone, partitioning and storage; a lock keeps two runs
  from building it twice, and `cache.stage` copies it to a disk local to the devices. Without a cache, every batch is
  encoded at every step, on fresh partitions.
- **Chunked encoding** (`chunks`). The points of a sample are cut into equal runs along a space-filling curve, and
  every run is partitioned and encoded on its own, one after the other; decoding goes the same way. The memory then
  scales with one run instead of the whole cloud, so samples of millions of points fit on one GPU. It applies to the
  cache, the training, the evaluation and the trained operator.
- **Gradient checkpointing** recomputes activations in the backward pass instead of storing them, for the same results
  in much less memory: of the processor (`processor.checkpointing`), for deeper or wider processors or more
  partitions, and of the frozen encoder and decoder (`backbone_checkpointing`, or `daedalus.load(...,
  checkpointing=True)`), for the `"physical"` loss, whose gradient flows through the decoder.
- **Several GPUs.** Every batch is split over all the local GPUs and the processor is replicated on each (data
  parallelism); the encoder and the decoder work on every device's own samples without communication.
- **Parallel reading.** Reader processes read the samples (`--workers`, by default the CPUs, at most 16 processes),
  threads build the next cached batches while a step runs, and a writer thread writes the cache while the next samples
  are encoded.
- **Long runs.** Every evaluation writes the training state, from which `--resume` continues an interrupted run.

A training run is described by one self-contained JSON config: the backbone, the number of partitions, the loss, the
data, the processor and the optimizer. **Every key is explained in [`configs/README.md`](configs/README.md).**

> [!WARNING]
> The configs come with the best settings, which assume a recent, large GPU. **FlashAttention**
> (`"attention_backend": "cudnn"`) needs an NVIDIA GPU of the Ampere generation or newer (compute capability 8.0 or
> higher, e.g. A100, RTX 30xx, RTX 40xx, L4, H100); on an older GPU or a CPU it fails, so set
> `processor.attention_backend` to `"xla"` there. Without FlashAttention, the attention stores a matrix per head that
> grows with the square of the partitions, and the batch sizes are sized for large GPUs: on a GPU with less memory,
> lower `batch_size` and `eval_batch_size`, and for the physical cooldown, which decodes, set `physical_space_size`
> or `cooldown.batch_size`. An 8 GB GPU without FlashAttention trains NS-Gauss at a `batch_size` and
> `eval_batch_size` of 16 with a `physical_space_size` of 4096.

### Training on the template task

The template task (`TemplateDataset` in `daedalus/downstream/data.py`) generates dummy samples: random sums of sines on
random points of [-1, 1]^2, mapped to the solutions of a screened Poisson equation. It needs no download.

1. Look at the config, [`configs/template.json`](configs/template.json).
2. Train:

   ```bash
   python -m daedalus.downstream.train --config configs/template.json --output runs/template
   ```

   Every epoch prints the training loss and the validation errors, and the best operator is written to
   `runs/template`. Train longer (`epochs`, `training_size`) for a better operator.
3. Use the trained operator:

   ```python
   import numpy as np
   from daedalus.downstream import TemplateDataset, load

   operator = load('runs/template')
   x, u_inp, u_out = TemplateDataset('test', training_size=0, validation_size=0, test_size=4).load(np.arange(4))
   u_pred = operator(x, u_inp)  # raw values in, raw values out: [B, N, C_out]
   ```

4. For a task of your own, [write a data loader](#writing-a-data-loader) (or use the included `grid` and `cloud`
   loaders), copy the config, point its `data` block to your loader and adjust the rest.

### A real dataset: NS-Gauss from RIGNO

[`configs/ns-gauss.json`](configs/ns-gauss.json) trains a processor on NS-Gauss, a 2D incompressible Navier–Stokes
dataset with Gaussian initial vorticity, in the unstructured version available on
[Zenodo](https://zenodo.org/records/15397980). The file holds 1500
trajectories of the velocity `u` [1500, 21, 16384, 2] (21 snapshots on 16384 randomly ordered points of the unit
square, the components (u_x, u_y)) and the coordinates `x` [1, 1, 16384, 2] shared by every trajectory, the layout the
`cloud` loader reads. The task is the evolution of the velocity from the first snapshot to the 15th
(`input_time_index` 0, `output_time_index` 14), every second snapshot (`time.downsample_factor` 2): a processor
conditioned on the lead time learns every step between two of these 8 snapshots, and the test rolls the first one out
to the last in two applications of eight snapshots each (`time.inference_window` 8, four of the used steps), in the
latent space.
[`configs/ns-gauss-static.json`](configs/ns-gauss-static.json) is the static version of the task, which maps the first
snapshot to the 15th in one jump.

1. Download the dataset (4.1 GB) into `data/`, which git ignores, and check it:

   ```bash
   mkdir -p data
   curl -L -o data/NS-Gauss.nc "https://zenodo.org/records/15397980/files/NS-Gauss.nc?download=1"
   md5sum data/NS-Gauss.nc   # 255b4ea5c01696f55c641f0589632297
   ```

2. Check how well the frozen backbone reconstructs the data, before training anything. This reads 8 test
   trajectories with all their 16384 points and autoencodes the velocity at snapshot 14 at increasing numbers of
   partitions:

   ```python
   import equinox as eqx
   import jax
   import numpy as np
   import daedalus
   from daedalus.downstream import CloudDataset

   data = CloudDataset('test', path='data/NS-Gauss.nc', inputs=[['u', 0], ['u', 1]],
                       outputs=[['u', 0], ['u', 1]], training_size=1024, validation_size=64,
                       test_size=64, output_time_index=14)
   x, _, u = data.load(np.arange(8))  # x [8, 16384, 2], u [8, 16384, 2]
   model = eqx.filter_jit(daedalus.load('med'))
   for P in (16, 64, 256, 1024):
       u_hat = model(x, u, P, jax.random.PRNGKey(0))
       print(f'P = {P:4d}: relative L1 error {100 * np.abs(u_hat - u).sum() / np.abs(u).sum():.2f}%')
   ```

   The error should fall as the partitions grow, without any training on this data.

3. Train (the `path` of the config is relative to the directory you run from):

   ```bash
   python -m daedalus.downstream.train --config configs/ns-gauss.json --output runs/ns-gauss
   ```

   The config uses all 16384 points of every trajectory (`space_size`) in 512 partitions, and trains for 100 epochs
   on 1024 trajectories (one pair of snapshots per trajectory per epoch), with 64 for validation and 64 for testing.
   It first encodes the 8 snapshots of every training and validation trajectory into the embedding cache, in
   `.cache/` (about 1.1 GB); later trainings with the same data and partitioning reuse it.

   Every epoch prints the training loss, the validation error (of the prediction of every next snapshot) and the
   reconstruction error of the targets by the autoencoder alone, a floor for the operator's error. The validation
   error should fall from epoch to epoch. At the end, the best operator is tested on the rollout from the first
   snapshot to the last.

4. Experiment from here: change the number of `partitions`, lower `space_size` for faster steps, try the `"physical"`
   loss or a larger processor, change the time span, the training window or the marching, or switch to the `sml`
   backbone for faster steps (its reconstructions are coarser). The other files of the Zenodo record work the same
   way: a time-dependent one evolves `u` from one snapshot to a later one, and a time-independent one (a single
   snapshot) maps its known parameters `c` to `u` (`"inputs": [["c", 0]]`, `"outputs": [["u", 0]]`, both time indices
   0, no `time` block).

### Writing a data loader

The training code is generic: everything task-specific lives in the data loader. **A loader must comply with the
interface the rest of the code relies on**, `Dataset` in [`daedalus/downstream/data.py`](daedalus/downstream/data.py),
whose docstring is the reference:

- It subclasses `daedalus.downstream.Dataset` and sets `channels_inp` and `channels_out`.
- Its constructor takes the split (`'train'`, `'validation'` or `'test'`) as its first argument, and the keys of the
  config's `data` block (all but `loader`) as keyword arguments, including `training_size`, `validation_size` and
  `test_size`.
- `len(dataset)` is the number of samples in the split.
- `dataset.load(indices)` returns the samples at the given indices, in their order, as three float32 numpy arrays:
  - `x`: `[B, N, D]` the coordinates,
  - `u_inp`: `[B, N, channels_inp]` the input functions at `x`,
  - `u_out`: `[B, N, channels_out]` the output functions at the same points `x`.

The rest of the code assumes that:

- the inputs and the outputs of a sample are given **on the same points** (interpolate them, or mark missing values by
  NaN);
- D is 2 or 3. The coordinates can be in any units, but the processor encodes the positions of the partitions
  at frequencies tuned to the box [-1, 1]^D, so a loader should rescale them to about that box (`grid` and `cloud` do);
- every sample of every split has **the same number of points N** (subsample a larger or irregular cloud to a fixed
  size);
- the values are **raw**: the training normalizes them per channel, and a NaN marks a missing value;
- the three splits are **disjoint**, and `load` is **deterministic** (the same sample at every call);
- `load` is cheap: it runs once per batch, synchronously.

`TemplateDataset` is the minimal example to copy. A loader outside this repository is selected by its import path,
`"loader": "my_package.my_module:MyDataset"`, so a project that uses Daedalus as a package or a submodule keeps its
loaders in its own code. Before writing one, check whether one of the two included file loaders already reads your
data:

- **`grid`** (`GridDataset`): a regular grid shared by all samples, in one HDF5 or netCDF4 file with the 1D axes `x`,
  `y` (and `z`) and every variable as `[M, (T,) Nx, Ny(, Nz)(, C)]`.
- **`cloud`** (`CloudDataset`): unstructured point clouds, shared or one per sample, in one HDF5 or netCDF4 file with
  the coordinates `x` as `[N, D]`, `[M, N, D]`, or the same with a time axis of length one as in the RIGNO datasets,
  and every variable as `[M, (T,) N(, C)]`.

Both find the time and component axes of every variable from its shape, read the inputs at `input_time_index` and the
outputs at `output_time_index`, take the test, validation and training rows in this order from the start of the file,
and keep a fixed random subset of `space_size` points per sample. Their keys are listed in
[`configs/README.md`](configs/README.md#data).

## Practical notes

### Memory: where it goes and what to change

Every stage holds different arrays, so the right setting depends on which stage runs out of memory. The error of an
out-of-memory names the compiled function that failed (`executable_name`): `jit_encode` is an encoding (in the
training, the cache build or the evaluation), `jit_train_step` a training step, `jit_validate` the processor and the
decoder of a validation on the cached codes, and `jit_process` those of an inference.

| Stage | What takes the memory | What lowers it |
|---|---|---|
| **Encoding** (cache build, uncached training, inference) | The encoder's activations on every (point, partition) pair of the batch: about `batch * N * overlap` rows of the encoder's width, for every channel. With `med` it is the largest cost of all. | `chunks` (one run of points at a time), a smaller `cache.batch_size` / `batch_size` / `eval_batch_size`, a smaller `space_size`, or the `sml` backbone. |
| **Training on the cache** (`"latent"` loss) | The processor and its optimizer, on `batch_size * partitions` tokens; nothing scales with the points. Without FlashAttention, the attention matrix of every head, `(partitions / members / windows)^2` per sample, dominates. | FlashAttention (`"attention_backend": "cudnn"`), `processor.checkpointing`, `windows` or `members`, a smaller `batch_size`. |
| **Training through the decoder** (`"physical"` loss, and the cooldown) | The encoder's forward pass (without a cache), the processor, and the decoder's backward pass, which stores the decoder's activations on every pair of the batch. | `physical_space_size` (with a cache, decode a random subset of the points: e.g. NS-Gauss at a batch of 16 fits in 8 GB with 4096 of its 16384 points), `backbone_checkpointing` (e.g. 3.8 GB down to 1.0 GB for one sample of 262K points with `sml`), `chunks`, a smaller `batch_size` or `cooldown.batch_size`, and the processor's settings above. |
| **Inference and evaluation** | The encoder, then the decoder, on every pair of the batch, and the processor's attention. | `chunks` (the encoder and the decoder hold one run at a time), a smaller `eval_batch_size`, and FlashAttention, `windows` or `members` for the processor. |
| **Host and disk** | The cache is memory-mapped: its pages stay in the host's page cache, which counts toward a job's memory on a cluster. | A local disk for `cache.directory` (see below), `"dtype": "float16"`, and enough host memory for the training split's codes. |

For example, on one 8 GB GPU without FlashAttention (`sml`, 64 points per partition, one sample): inference fits
4.2 million points in one piece, and 33.5 million points in 16 chunks. With 256 points per partition, a training step
on the cache fits 4096 partitions, where the processor's attention sets the limit, and a step through the decoder
fits 262K points without `backbone_checkpointing` and 1 million points with it.

### More tips

- **Mixed precision** runs the matmuls in bf16, which is fast on GPUs from Ampere on. Older GPUs emulate it, so set
  `processor.mixed_precision` to `false` there if the processor is slow.
- **Jitting.** Keep the encoder and the processor in separate jitted calls, as `Operator.__call__` and the training
  script do: XLA has been seen to miscompile the encoder when it is fused with a processor into one graph.
- **Put the cache on a disk local to the devices.** Once the cache is built, every training step reads its codes from
  `cache.directory`. On a network or shared file system, these reads can become the bottleneck, and the GPU waits for
  the disk. On an HPC cluster, a node-local scratch disk (an SSD or a RAM disk) can typically be allocated with the job:
  point `cache.directory` there, or keep the persistent cache on the shared file system and set `cache.stage` to the
  local disk, which copies the cache there at the start of every run.
- **Compress large caches.** A cache that does not fit in the host's memory is read from disk at every epoch. An 8-bit
  float (`"dtype": "e4m3"`) halves the embeddings of float16, and a product codebook (`cache.codebook`) stores a
  64-dimensional embedding in 8 bytes; the frames and the loss weights are quantized by default.
- **Slow data reading slows the caching.** Building the cache reads every training sample once. If the data sits on a
  slow or remote disk, or in a compressed file, the build is bound by the reads rather than by the encoder; copy the
  data to a local disk first when you can.
- **Read large data in parallel.** The training, the cache build and the evaluation read the data with reader
  processes (`--workers`), each with its own loader, and build the cached batches with threads. Processes matter for
  HDF5 and netCDF files: h5py serializes all reads within one process, so threads alone do not read such a file
  faster. Parallel reads pay off most on network and parallel file systems, which serve many requests at once. Your
  own loader is built anew in every reader process from the config, so it must be importable and open its files in
  `__init__`; a script that starts a training must guard it with `if __name__ == '__main__':`.
- **Chunked inference and chunked caching for very large problems.** Encoding a whole cloud at once holds all its
  points and all their partition assignments on the device; for millions of points, that exceeds the memory of one GPU.
  With `chunks` = K, the points are sorted along a space-filling curve and cut into K equal runs of nearby points; every
  run is partitioned into `partitions / K` partitions and encoded on its own, one run after the other, and decoded the
  same way. The memory is that of one run, while the code holds all the partitions. *Chunked caching* encodes the
  training split this way when the cache is built; *chunked inference* runs a trained operator (or
  `model.encode(..., chunks=K)` and `model.decode`) this way. For example, a 3D cloud of 4.2 million points in 32768
  partitions runs out of memory on an 8 GB GPU when encoded whole, but encodes and decodes with `chunks` = 128 (runs of
  32768 points in 256 partitions) at a 0.13% reconstruction error with `med`; 16.8 million points encode the same way
  with `chunks` = 512. The reconstruction error is nearly that of the unchunked encoding (e.g. 0.21% against 0.20% for
  1 million points in 8192 partitions). Choose the smallest K at which one run fits comfortably; the number of points
  and `partitions` must be divisible by it.

## Citation

If you use Daedalus, please cite:

```bibtex
@misc{mousavi2026daedalus,
  title={Self-Supervised Learning of Universal Latent Spaces for Operator Learning},
  author={Sepehr Mousavi and Levi Lingsch and Siddhartha Mishra and Laura De Lorenzis},
  year={2026},
  eprint={2611.05735},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
}
```

> [!NOTE]
> **This repository is a more recent, stable version of Daedalus.** The model has been upgraded since the release of the
> [pre-print](https://arxiv.org/abs/2611.05735) and the [website](https://daedalus.ethz.ch), which describe the
> earlier version, so some details and numbers differ from theirs. The major updates:
>
> - **3D backbones for 1D, 2D and 3D functions and tasks.** One code serves every dimension, and the shipped backbones
>   are 3D: coordinates of fewer dimensions are padded with zeros, so a 2D field lies on a plane and a function on a
>   curve lies on a line of the 3D space, with no other change.
> - **k-mids partitioning.** The partition centres are the midrange of their points (the centre of their bounding box)
>   instead of their mean, so repeated or redundant points cannot move a partition's frame (k-means remains an
>   option), and the curve start is cut by distinct curve cells, so repeated points no longer leave empty partitions.
> - **Density-weighted encoding.** The encoder averages the points of a partition over its area instead of over its
>   points, so clustered, repeated or non-uniformly sampled points do not dominate a partition.
> - **Unbounded decoding with a smooth partition of unity.** The decoder has no output bound (it used to end in a
>   `tanh`), which is more accurate between the points and gives cleaner gradients, and it blends the decodes of
>   overlapping partitions with Gaussian weights instead of a plain mean, which removes the seams between partitions.
>
> The two shipped backbones, `sml` and `med`, are the 3D successors of the small and the medium backbone of the
> pre-print and the website.


## License

Copyright 2026 ETH Zurich, Sepehr Mousavi.

Daedalus, including the shipped checkpoints, is released under the [Apache License 2.0](LICENSE).
