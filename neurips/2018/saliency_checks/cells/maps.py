# @name Seven ways to ask where a network looked
# Each gives one number for each color of each point, or for GradCAM for each point. `score` takes
# pictures and gives one number for each, `black` is a picture of nothing.
NOISE, LOOKS = 0.15, 12


def slope_of(score, x):
    return jax.grad(lambda x: score(x).sum())(x)


def mean_slope(score, pictures):
    """The mean slope over several lots of the same pictures, all in one go."""
    lots, count = pictures.shape[:2]
    slopes = slope_of(
        lambda x: score(x).reshape(lots, count), pictures.reshape(-1, *pictures.shape[2:])
    )
    return slopes.reshape(pictures.shape).mean(0)


def smoothed(score, x, key):
    """The mean slope at pictures with noise on them, the noise 0.15 times their range."""
    spread = NOISE * (x.max((1, 2, 3), keepdims=True) - x.min((1, 2, 3), keepdims=True))
    return mean_slope(score, x + spread * jax.random.normal(key, (LOOKS, *x.shape)))


def along_the_way(score, x, black):
    """Integrated gradients: the mean slope on the way from black to the picture, times the
    picture less black."""
    steps = (jnp.arange(LOOKS) + 0.5) / LOOKS
    way = black + steps[:, None, None, None, None] * (x - black)
    return mean_slope(score, way) * (x - black)


def grad_cam(last_maps, rest, side):
    """How much each place of the last maps speaks for the answer: the maps added up, each times
    its mean slope, what is below 0 cut, and stretched to the size of the picture."""
    slopes = slope_of(rest, last_maps)
    marks = jax.nn.relu((last_maps * slopes.mean((1, 2), keepdims=True)).sum(3))
    return jax.image.resize(marks, (len(marks), side, side), "linear")[..., None]


def all_maps(lower, rest, x, black, key):
    """`lower(x, guided)` gives the last maps, `rest(maps)` the score of the answer asked about."""

    def score(x):
        return rest(lower(x, False))

    slope = slope_of(score, x)
    guided = slope_of(lambda x: rest(lower(x, True)), x)
    marks = grad_cam(lower(x, False), rest, x.shape[1])
    return {
        "slope": slope,
        "smoothed slope": smoothed(score, x, key),
        "picture times slope": x * slope,
        "integrated gradients": along_the_way(score, x, black),
        "guided backpropagation": guided,
        "GradCAM": marks,
        "guided GradCAM": guided * marks,
    }


def ranks(values):
    """Places in order, ties sharing their mean place."""
    _, where, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[where.ravel()]


def alike(one, other, signed):
    """Rank correlation of two maps, one number a point: the colors added up, with their signs or
    without. Nothing if one of them is blank, which GradCAM's can be."""
    one, other = (
        np.asarray(m if signed else np.abs(m), float).sum(-1).ravel() for m in (one, other)
    )
    if one.std() == 0 or other.std() == 0:
        return np.nan
    return float(np.corrcoef(ranks(one), ranks(other))[0, 1])
