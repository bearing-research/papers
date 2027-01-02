# @name Sixteen waves, drawn in four ways
# @timeout 7200
# Now 1,024 points of a curve are shown and the 1,024 between them asked for, as in the authors'
# notebook: 16 frequencies drawn by chance, or all 1 to 512 of them at once.
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

SHOWN, DRAWN = 1024, 16
SCALES = 2.0 ** np.linspace(-4, 2.75, 7)
# The factor is what the authors multiply the scale by, so that the four are about as wide.
SHAPES = {
    "bell": lambda key, scale: 32 * scale * jax.random.normal(key, (DRAWN,)),
    "even": lambda key, scale: 64 * scale * jax.random.uniform(key, (DRAWN,)),
    "even in the logs": lambda key, scale: (80 * scale) ** jax.random.uniform(key, (DRAWN,)),
    "two-sided": lambda key, scale: 20 * scale * jax.random.laplace(key, (DRAWN,)),
}
KINDS = {
    0.5: 0.4,
    1.0: 0.75,
    1.5: 1.5,
}  # kinds of curve, and the authors' best fading for all waves
CURVES = 2


def half_squares_of(layers, told):
    seen, told = told
    return ((answer(layers, seen)[:, 0] - told) ** 2).sum() / 2


def tried(key, curve, weights, frequencies):
    """Errors on the points shown and between them after 1,000 steps of Adam."""
    places = jnp.arange(2 * SHOWN)[:, None] / (2 * SHOWN)
    weights = weights / jnp.sqrt((weights**2).sum())
    seen = waves(places, weights, frequencies[:, None])
    layers = start(key, (seen.shape[1], 256, 256, 256, 1), by_inputs)
    layers = learn(half_squares_of, layers, (seen[::2], curve[::2]), 2e-3, 1000)
    off = (answer(layers, seen)[:, 0] - curve) ** 2
    return float(off[::2].mean()), float(off[1::2].mean())


rows = []
for kind, fading in KINDS.items():
    curves = [curve_of(jax.random.key(50 + n), 2 * SHOWN, kind, 2 * SHOWN) for n in range(CURVES)]
    lowest = min(curve.min() for curve in curves)
    width = max(curve.max() for curve in curves) - lowest
    for number, curve in enumerate(curves):
        curve = jnp.float32((curve - lowest) / width - 0.5)
        turns = jnp.arange(1.0, SHOWN // 2 + 1)
        shown, between = tried(jax.random.key(number), curve, turns**-fading, turns)
        rows.append((kind, number, "all of them", np.nan, np.nan, shown, between))
        for shape, draw in SHAPES.items():
            for n, scale in enumerate(SCALES):
                key, other = jax.random.split(jax.random.key(1000 * number + n))
                drawn = draw(key, scale)
                shown, between = tried(other, curve, jnp.ones(DRAWN), drawn)
                spread = float(jnp.sqrt((drawn**2).mean()))
                rows.append((kind, number, shape, scale, spread, shown, between))
spread_runs = pd.DataFrame(
    rows,
    columns=["kind", "curve", "drawn", "scale", "spread", "error on the points shown", "error"],
)
spread_runs.groupby(["kind", "drawn", "scale"], sort=False, dropna=False)["error"].mean().unstack(
    "drawn"
)
