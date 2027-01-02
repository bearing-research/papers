# @name A spring and a pendulum
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

STARTS = 5


def spring(q, p):
    return q**2 + p**2


def pendulum(q, p):
    return 3 * (1 - np.cos(q)) + p**2


def follow(slope, state, span, steps, shown):
    """Runge and Kutta's even steps from many states at once. Keeps `shown` evenly spaced moments,
    the first among them."""
    every, size = steps // (shown - 1), span / steps
    kept = [state]
    for step in range(every * (shown - 1)):
        one = slope(state)
        two = slope(state + size / 2 * one)
        three = slope(state + size / 2 * two)
        four = slope(state + size * three)
        state = state + size / 6 * (one + 2 * two + 2 * three + four)
        if (step + 1) % every == 0:
            kept.append(state)
    return np.stack(kept, 1)


TRUE_SLOPES = {
    "spring": lambda s: np.stack([2 * s[..., 1], -2 * s[..., 0]], -1),
    "pendulum": lambda s: np.stack([2 * s[..., 1], -3 * np.sin(s[..., 0])], -1),
}
ENERGY = {"spring": spring, "pendulum": pendulum}
LEAST, MOST = {"spring": 0.1, "pendulum": 1.3}, {"spring": 1.0, "pendulum": 2.3}
MOMENTS = {"spring": 30, "pendulum": 45}


def some_starts(rng, system, many):
    """Places and momenta in any direction from rest, at a distance the authors drew theirs from."""
    way = rng.uniform(-1, 1, (many, 2))
    far = rng.uniform(LEAST[system], MOST[system], (many, 1))
    return way / np.linalg.norm(way, axis=1, keepdims=True) * far


def watched(rng, system, noise=0.1, runs=50):
    """Half the runs to learn from and half to test on: noisy states with their exact slopes."""
    seen = MOMENTS[system]
    states = follow(TRUE_SLOPES[system], some_starts(rng, system, runs), 3.0, 20 * (seen - 1), seen)
    slopes = TRUE_SLOPES[system](states)
    noisy = states + noise * rng.standard_normal(states.shape)
    half = runs // 2
    return [
        x[part].reshape(-1, 2) for part in (slice(half), slice(half, None)) for x in (noisy, slopes)
    ]


data = {
    system: [
        np.stack(x)
        for x in zip(*(watched(np.random.default_rng(s), system) for s in range(STARTS)))
    ]
    for system in ENERGY
}
pd.DataFrame(
    [
        {
            "system": system,
            "runs to learn from": 25,
            "moments in each": MOMENTS[system],
            "states": x.shape[1],
        }
        for system, (x, *_) in data.items()
    ]
)
