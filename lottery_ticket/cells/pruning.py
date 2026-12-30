# @name Which weights stay
import os

from joblib import Parallel, delayed, parallel_config

STEPS = 30_000  # The paper trains for 50,000.
SHARES = [0.2, 0.2, 0.1]  # What each layer loses in a round. The last one loses half as much.
SHAPES = list(zip(SIZES, SIZES[1:], strict=False))


def as_places(masks):
    """The weights that stay, from a yes or no for each, as places in each layer's table."""
    return [
        np.flatnonzero(np.unpackbits(m, count=w * h))
        for m, (w, h) in zip(masks, SHAPES, strict=True)
    ]


def as_masks(keep):
    """The same as bits, which take little room."""
    masks = []
    for places, (wide, high) in zip(keep, SHAPES, strict=True):
        mask = np.zeros(wide * high, bool)
        mask[places] = True
        masks.append(np.packbits(mask))
    return masks


def without_smallest(keep, weights, counts):
    """Of the weights in *keep*, the *counts* of each layer that ended up furthest from 0."""
    smaller = []
    for places, weight, count in zip(keep, weights, counts, strict=True):
        far = np.abs(weight.ravel()[places])
        smaller.append(np.sort(places[np.argsort(far, kind="stable")[len(far) - count :]]))
    return smaller


def after_a_round(keep, weights):
    counts = [round(len(p) * (1 - share)) for p, share in zip(keep, SHARES, strict=True)]
    return without_smallest(keep, weights, counts)


def share_left(keep):
    """Of all the weights, how many in a hundred stay."""
    return 100 * sum(map(len, keep)) / sum(w * h for w, h in SHAPES)


def ready(parts):
    """Pixels from 0 to 1, as the network wants them."""
    return {name: (x.astype("f4") / np.float32(255), y) for name, (x, y) in parts.items()}


def side_by_side(function, jobs):
    """Run the jobs on every core, one thread each."""
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=os.cpu_count())(delayed(function)(*job) for job in jobs)


rounds = []
