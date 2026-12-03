"""The partitioner: Lloyd iterations from a space-filling-curve start, with overlap.

A cloud of N points is cut into n partitions in three steps:

1. Start: the points are sorted along a randomly rotated Morton (Z-order) curve and cut into n
   runs of equal numbers of distinct curve cells, so the first partitions are compact and of
   similar sizes.
2. Lloyd iterations: every point is assigned to the nearest centre among the centres near its
   current one, and every centre is recomputed from its members. With `lloyd` 'first_exact', the
   first iteration assigns every point to its nearest centre among all of them instead, which
   keeps centres from getting stranded where the curve start put them (e.g. in a gap of a thin
   or holed geometry) at the cost of N n distances once. Two kinds of centres are
   supported (`aggregation`):
     - 'midrange' (k-mids): the per-axis midrange (min + max) / 2 of the members, the centre of
       their bounding box. The shipped checkpoints were trained with it.
     - 'mean' (k-means): the mean of the members.
3. Overlap: with `overlap` > 1, int(overlap * N) assignments are made in all: every point's own
   (nearest) partition, and the surplus to the (point, partition) pairs of the lowest distance
   ratio dist(x, c)^2 / min_c' dist(x, c')^2 over the whole cloud, so that a partition also takes
   the points just outside its boundary.

Every function here takes ONE cloud x [N, D]; `Autoencoder.partition` maps them over a batch. The
nearest-centre searches are local (among a table of the nearest centres) and chunked, so that no
[N, n] matrix of distances is ever held whole.
"""

from functools import partial

import jax
import jax.numpy as jnp

# The kinds of centres of the Lloyd iterations: k-mids and k-means
AGGREGATIONS = ('midrange', 'mean')
# The assignment of the Lloyd iterations: 'local' (among the centres near a point's current one,
# every iteration) or 'first_exact' (among all the centres in the first iteration, then local)
LLOYD_MODES = ('local', 'first_exact')
# The (point, cluster) pairs one step of a nearest-cluster search scores at once
SCORE_CHUNK = 2 ** 24
# Bits per axis of the Morton curve of the start, per spatial dimension ((2^bits)^D cells must fit
# an int32)
CURVE_BITS = {2: 12, 3: 10}
# The local search scores a point against the centres nearest to its current one, per dimension
LOCAL_CANDIDATES = {2: 16, 3: 32}
# The width of the neighbour table of the centres (itself first), per spatial dimension
TABLE_WIDTH = {2: 16, 3: 32}
# The most steps of the final assignment's walk to ever nearer centres, per spatial dimension
WALK_STEPS = {2: 32, 3: 32}
# The overlap keeps this many candidate clusters per point and per started unit of the surplus
# assignments, per spatial dimension
OVERLAP_KEEP = {2: 8, 3: 12}


def map_points(fn, xs, n: int):
    """Apply `fn` to chunks of the points `xs` (a pytree of arrays sharing the leading point axis),
    each chunk scored against `n` clusters within SCORE_CHUNK pairs, and concatenate the results.
    A cloud that fits in one chunk is passed whole."""
    N = jax.tree.leaves(xs)[0].shape[0]
    c = max(1, SCORE_CHUNK // n)
    if N <= c:
        return fn(xs)
    steps = -(-N // c)
    pad = steps * c - N

    def chunked(a):
        if pad:
            a = jnp.concatenate([a, jnp.broadcast_to(a[:1], (pad, *a.shape[1:]))])
        return a.reshape(steps, c, *a.shape[1:])

    out = jax.lax.map(fn, jax.tree.map(chunked, xs))
    return jax.tree.map(lambda a: a.reshape(steps * c, *a.shape[2:])[:N], out)


def squared_distances(x, centers):
    """The squared distances [N, k] of the points x [N, D] to the centres [k, D], as a sum over
    the coordinates so that an argmin consuming it fuses and never holds the matrix."""
    return sum((x[:, None, i] - centers[None, :, i]) ** 2 for i in range(x.shape[-1]))


def random_rotation(key, dim: int):
    """A uniformly random rotation [dim, dim]: the QR decomposition of a Gaussian matrix, with
    determinant +1."""
    q, r = jnp.linalg.qr(jax.random.normal(key, (dim, dim)))
    q = q * jnp.sign(jnp.diag(r))[None, :]
    return q.at[:, -1].multiply(jnp.sign(jnp.linalg.det(q)))


def morton_codes(q, bits: int):
    """The Morton (Z-order) codes of the integer cell coordinates q [N, D] in [0, 2^bits): their
    bits interleaved."""
    D = q.shape[-1]
    assert D * bits <= 31, f'a Morton code of {bits} bits per axis in {D}D does not fit an int32'
    code = jnp.zeros(q.shape[0], jnp.int32)
    for b in range(bits):
        for i in range(D):
            code = code | (((q[:, i] >> b) & 1) << (D * b + i))
    return code


def curve_codes(key, x, bits: int):
    """The Morton code of every point of x [N, D] on a (2^bits)^D grid over the bounding box of
    the cloud, rotated at random by `key`."""
    xr = x @ random_rotation(key, x.shape[-1]).T.astype(x.dtype)
    lo, hi = xr.min(0), xr.max(0)
    q = jnp.floor((xr - lo) / (hi - lo + 1e-9) * (2 ** bits - 1)).astype(jnp.int32)
    return morton_codes(q, bits)


def neighbour_table(centers, m: int):
    """The indices [k, m] of the m centres nearest to every centre of `centers` [k, D], itself
    first."""
    return map_points(
        lambda cc: jax.lax.top_k(-squared_distances(cc, centers), m)[1], centers,
        centers.shape[0])


def aggregate(x, labels, k: int, centers, aggregation: str):
    """The centres [k, D] of the clusters `labels` [N] of the points x [N, D]: the per-axis
    midrange of their members ('midrange', k-mids) or their mean ('mean', k-means). An empty
    cluster keeps its centre from `centers`."""
    if aggregation == 'midrange':
        lo = jax.ops.segment_min(x, labels, num_segments=k)
        hi = jax.ops.segment_max(x, labels, num_segments=k)
        return jnp.where(jnp.isfinite(lo[:, :1]), (lo + hi) / 2, centers)
    if aggregation == 'mean':
        sums = jax.ops.segment_sum(x, labels, num_segments=k)
        counts = jax.ops.segment_sum(jnp.ones_like(x[:, :1]), labels, num_segments=k)
        return jnp.where(counts > 0, sums / jnp.maximum(counts, 1.0), centers)
    raise ValueError(f'unknown aggregation {aggregation!r}; one of {AGGREGATIONS}')


@partial(jax.jit, static_argnums=(2, 3, 4, 5))
def fit(key, x, k: int, iterations: int, aggregation: str, lloyd: str = 'local'):
    """Lloyd iterations on x [N, D] from the curve start, every iteration assigning a point among
    the centres near its current one, and recomputing the centres by `aggregation`. With `lloyd`
    'first_exact', the first of the `iterations` assigns every point among all the centres.

    Returns:
        centers: [k, D] the centres.
        labels: [N] the cluster of every point.
        table: [k, TABLE_WIDTH] the neighbour table of the final centres.
    """
    N, D = x.shape
    codes = curve_codes(key, x, CURVE_BITS[D])
    order = jnp.argsort(codes)
    sorted_codes = codes[order]
    # NOTE: The runs count distinct curve cells, not points, so all copies of a point fall in one
    # run
    rank = jnp.cumsum(jnp.concatenate([
        jnp.zeros(1, jnp.int32),
        (sorted_codes[1:] != sorted_codes[:-1]).astype(jnp.int32),
    ]))
    runs = jnp.minimum((rank.astype(jnp.float32) * (k / (rank[-1] + 1))).astype(jnp.int32), k - 1)
    labels = jnp.zeros(N, jnp.int32).at[order].set(runs)
    centers = aggregate(x, labels, k, jnp.zeros((k, D), x.dtype), aggregation)

    if lloyd == 'first_exact' and iterations > 0:
        # One exact iteration: the nearest of all the centres, scored in chunks of points
        labels = map_points(lambda xc: jnp.argmin(squared_distances(xc, centers), axis=1), x, k)
        centers = aggregate(x, labels, k, centers, aggregation)
        iterations = iterations - 1

    # NOTE: The table the local iterations search, of the centres they start from
    nbrs = neighbour_table(centers, min(k, TABLE_WIDTH[D]))[:, :min(k, LOCAL_CANDIDATES[D])]

    def assign(centers, labels):
        def chunk(inputs):
            xc, lc = inputs
            cand = nbrs[lc]
            dists_sq = sum((xc[:, None, i] - centers[cand, i]) ** 2 for i in range(D))
            return jnp.take_along_axis(cand, jnp.argmin(dists_sq, axis=1)[:, None], axis=1)[:, 0]
        return map_points(chunk, (x, labels), nbrs.shape[1])

    def step(carry, _):
        centers, labels = carry
        labels = assign(centers, labels)
        return (aggregate(x, labels, k, centers, aggregation), labels), None

    if iterations > 0:
        (centers, labels), _ = jax.lax.scan(step, (centers, labels), None, length=iterations)
    # NOTE: The table of the final centres: a walk on the one the iterations used stops a cell
    # short for a few points
    table = neighbour_table(centers, min(k, TABLE_WIDTH[D]))
    return centers, labels, table


def curve_guess(x, centers):
    """A starting centre for every point of x [N, D] without a label to walk from: of the two
    centres around it in the order of a Morton curve over the points' bounding box, the nearer.
    Neighbours along the curve are mostly neighbours in space, so the walk has at most a few cells
    to go from there."""
    k = centers.shape[0]
    bits = CURVE_BITS[x.shape[-1]]
    lo, hi = jnp.min(x, axis=0), jnp.max(x, axis=0)

    def cells(p):
        q = jnp.floor((p - lo) / (hi - lo + 1e-9) * (2 ** bits - 1))
        return jnp.clip(q, 0, 2 ** bits - 1).astype(jnp.int32)

    codes = morton_codes(cells(centers), bits)
    order = jnp.argsort(codes)
    i = jnp.searchsorted(codes[order], morton_codes(cells(x), bits))
    before, after = order[jnp.clip(i - 1, 0, k - 1)], order[jnp.clip(i, 0, k - 1)]

    def dist(c):
        return sum((x[:, d] - centers[c, d]) ** 2 for d in range(x.shape[-1]))

    return jnp.where(dist(before) <= dist(after), before, after)


def walk(x, centers, table, labels):
    """The nearest centre of every point: from its label, step to the nearest of the centres
    around the current one until no point moves (at most WALK_STEPS steps)."""
    near = table[:, :LOCAL_CANDIDATES[x.shape[-1]]]

    def step(labels):
        def chunk(inputs):
            xc, lc = inputs
            cand = near[lc]
            dists_sq = sum((xc[:, None, i] - centers[cand, i]) ** 2 for i in range(xc.shape[-1]))
            return jnp.take_along_axis(cand, jnp.argmin(dists_sq, axis=1)[:, None], axis=1)[:, 0]
        return map_points(chunk, (x, labels), near.shape[1])

    def body(state):
        labels, _, i = state
        moved = step(labels)
        return moved, jnp.any(moved != labels), i + 1

    def cond(state):
        return state[1] & (state[2] < WALK_STEPS[x.shape[-1]])

    labels, _, _ = jax.lax.while_loop(cond, body, (labels, True, 0))
    return labels


def lowest(score, cand, keep: int):
    """The `keep` lowest scores of every row of score [N, m] and their entries of cand [N, m], as
    (negated scores, entries), by repeated argmin."""
    rows = jnp.arange(score.shape[0])
    negs, picks = [], []
    for _ in range(keep):
        j = jnp.argmin(score, axis=1)
        negs.append(-score[rows, j])
        picks.append(cand[rows, j])
        score = score.at[rows, j].set(jnp.inf)
    return jnp.stack(negs, axis=1), jnp.stack(picks, axis=1)


def overlap_candidates(x, centers, table, labels, keep: int):
    """Every point's best candidate clusters for the overlap among its own and the neighbours of
    its own, as (negated distance ratios [N, keep], clusters [N, keep]), its own first at +inf so
    that it is always kept."""
    m = table.shape[1]

    def chunk(inputs):
        xc, lc = inputs
        cand = table[lc].at[:, 0].set(lc)
        dists_sq = sum((xc[:, None, i] - centers[cand, i]) ** 2 for i in range(xc.shape[-1]))
        score = dists_sq / (jnp.min(dists_sq, axis=1, keepdims=True) + 1e-12)
        # NOTE: A copy of the own cluster among the neighbours (a centre tied at distance zero) is
        # never kept
        copy = (cand == lc[:, None]).at[:, 0].set(False)
        score = jnp.where(copy, jnp.inf, score).at[:, 0].set(-jnp.inf)
        return lowest(score, cand, min(keep, m))

    return map_points(chunk, (x, labels), m)


def cluster(key, x, n: int, iterations: int, aggregation: str = 'midrange',
            subsample: float = 1, lloyd: str = 'local'):
    """The clustering of the cloud x [N, D] into n partitions: the fitted centres [n, D], the
    labels [N] of the fit (None when it ran on a subsample) and the neighbour table of the centres
    [n, TABLE_WIDTH]. With `subsample` > 1, the Lloyd iterations run on a random 1 / `subsample`
    of the points (without replacement), which follows the density of the cloud as the whole
    cloud does at a fraction of the cost."""
    assert aggregation in AGGREGATIONS, f'unknown aggregation {aggregation!r}'
    assert lloyd in LLOYD_MODES, f'unknown lloyd {lloyd!r}; one of {LLOYD_MODES}'
    assert subsample >= 1, 'the subsample factor divides the points: it is at least 1'
    # NOTE: The key chain of the code the backbones were trained with, so that a key draws the
    # same partitions
    key = jax.random.split(key, 1)[0]
    key_sub, key = jax.random.split(key)
    key = jax.random.split(key)[0]
    M = -(-x.shape[0] // subsample)
    if M >= x.shape[0]:
        return fit(key, x, n, iterations, aggregation, lloyd)
    assert M >= n, f'a subsample of {M} points cannot hold {n} partitions: lower the subsample'
    x_fit = x[jax.random.permutation(key_sub, x.shape[0])[:int(M)]]
    centers, _, table = fit(key, x_fit, n, iterations, aggregation, lloyd)
    return centers, None, table


def assign(x, centers_fit, table, labels, n: int, overlap: float, aggregation: str = 'midrange'):
    """Assign the points x [N, D] to a clustering (`cluster`): every point walks to its nearest
    centre, from its label of the fit, or without labels (None) from its guess along the curve
    (`curve_guess`). The same points and clustering always give the same assignments without
    labels, which is what the chunked mode relies on to assign a chunk again when it decodes it.

    Returns (centers, assignments) as `partition`.
    """
    N, D = x.shape
    if labels is None:
        labels = curve_guess(x, centers_fit)
    labels = walk(x, centers_fit, table, labels)
    centers = aggregate(x, labels, n, centers_fit, aggregation)

    K = min(max(N, int(overlap * N)), N * n)
    if K == N:
        idx_x, idx_c = jnp.arange(N), labels
    else:
        keep = OVERLAP_KEEP[D] * -(-(K - N) // N)
        neg, cand = overlap_candidates(x, centers_fit, table, labels, keep)
        # The K highest negated ratios: every point's own pair (+inf) first, then the surplus
        _, flat = jax.lax.top_k(neg.reshape(-1), K)
        idx_x, idx_c = flat // neg.shape[1], cand.reshape(-1)[flat]

    assignments = jnp.stack([idx_x, idx_c], axis=-1)
    return centers, assignments[jnp.argsort(assignments[:, 1])]


def partition(key, x, n: int, iterations: int, overlap: float, aggregation: str = 'midrange',
              subsample: float = 1, lloyd: str = 'local'):
    """Partition the cloud x [N, D] into n partitions (see the module docstring): `cluster`, then
    `assign` from the labels of the fit.

    Args:
        key: The key of the random rotation of the curve start.
        x: [N, D] the points.
        n: The number of partitions.
        iterations: The number of Lloyd iterations.
        overlap: The number of assignments per point; 1.0 assigns every point to its nearest
            partition alone, and above it the partitions overlap.
        aggregation: The centres, 'midrange' (k-mids) or 'mean' (k-means).
        subsample: Fit the clustering on a random 1 / `subsample` of the points (see `cluster`);
            every point is assigned all the same.
        lloyd: The assignment of the Lloyd iterations, 'local' or 'first_exact' (see `fit`).

    Returns:
        centers: [n, D] the centres of the partitions, recomputed from their final members.
        assignments: [K, 2] the (point, partition) pairs, K = min(int(overlap * N), N n) (at least
            N), sorted by partition.
    """
    centers_fit, labels, table = cluster(key, x, n, iterations, aggregation, subsample, lloyd)
    return assign(x, centers_fit, table, labels, n, overlap, aggregation)
