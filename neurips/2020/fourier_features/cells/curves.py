# @name Learn a few points of a curve, and work out what wide networks would do
# @timeout 7200
# Each curve is a sum of waves of random heights, with less of the faster ones, as in the authors'
# notebook. A network is shown 32 points of it and asked for the 224 between them. It learns by
# plain steps, all 32 points at once. The authors take 50,000 steps of 0.00001; with steps so small
# only the two multiplied matter, so this takes 5,000 of 0.0001.
import jax
import numpy as np
import pandas as pd

KNOWN, TIMES = 32, 8
WIDE, STEP, STEPS = 1024, 1e-4, 5000
LOOKS = 51  # times at which the errors are noted, from the start to the end
FADING = {"all waves alike": 0.0, "less of the faster ones": 1.0, "only the slowest": np.inf}


def curve_of(key, points, fading, kept):
    """`points` values of a random curve, its waves weighted by 1 / (number of turns) ^ fading.
    Of the list of frequencies, those from number `kept` on are left out."""
    order = np.minimum(np.arange(points), points - np.arange(points)) + 1.0
    weights = np.where(np.arange(points) < kept, order**-fading, 0)
    parts = np.asarray(jax.random.normal(key, (points, 2)))
    return np.real(np.fft.ifft((parts[:, 0] + 1j * parts[:, 1]) * weights))


def kernel_of(ours, theirs, width, layers=4):
    """How much a step on one place moves the answer at another, for a network so wide that its
    weights hardly move: the neural tangent kernel, for weights drawn by `by_inputs`."""
    count = ours.shape[1]
    alike, moved = ours @ theirs.T / count, ours @ theirs.T + 1
    one, other = (ours**2).sum(1) / count, (theirs**2).sum(1) / count
    for _ in range(layers - 1):
        sizes = np.sqrt(np.outer(one, other)) + 1e-12
        angle = np.arccos(np.clip(alike / sizes, -1, 1))
        both_on = (np.pi - angle) / (2 * np.pi)
        alike = sizes * (np.sin(angle) + (np.pi - angle) * np.cos(angle)) / (2 * np.pi)
        moved = moved * both_on + width * alike + 1
        one, other = one / 2, other / 2
    return moved


def half_squares(layers, seen, told):
    return ((answer(layers, seen)[:, 0] - told) ** 2).sum() / 2


@jax.jit
def followed(layers, seen, told, everywhere):
    """The network's answers everywhere at each of the `LOOKS`."""

    def step(layers, _):
        slopes = jax.grad(half_squares)(layers, seen, told)
        return jax.tree.map(lambda w, g: w - STEP * g, layers, slopes), None

    def stretch(layers, _):
        said = answer(layers, everywhere)[:, 0]
        return jax.lax.scan(step, layers, length=STEPS // (LOOKS - 1))[0], said

    return jax.lax.scan(stretch, layers, length=LOOKS)[1]


def foretold(first, seen, told, everywhere):
    """The same answers by the kernel: each pattern in the error fades at its own pace, from the
    answers the network starts with."""
    within, across = kernel_of(seen, seen, WIDE), kernel_of(everywhere, seen, WIDE)
    paces, patterns = np.linalg.eigh(within)
    error = patterns.T @ (told - first[::TIMES])
    out = []
    for done in np.linspace(0, STEP * STEPS, LOOKS):
        out.append(first + across @ (patterns @ (-np.expm1(-paces * done) / paces * error)))
    return np.array(out)


places = np.arange(KNOWN * TIMES)[:, None] / (KNOWN * TIMES)
turns = np.arange(1, KNOWN // 2 + 1)
between = np.arange(KNOWN * TIMES) % TIMES != 0
rows, learned_curves = [], {}
for number in range(4):
    key = jax.random.key(number)
    curve = curve_of(key, KNOWN * TIMES, 1.0, KNOWN * TIMES // 4)
    curve = (curve - curve.min()) / np.ptp(curve) - 0.5
    for name, fading in {**FADING, "no waves": None}.items():
        if fading is None:
            everywhere = places - 0.5
        else:
            weights = turns**-fading
            weights = weights / np.sqrt((weights**2).sum())
            everywhere = np.asarray(waves(places, weights, turns[:, None].astype(np.float32)))
        layers = start(
            jax.random.key(100 + number), (everywhere.shape[1], WIDE, WIDE, WIDE, 1), by_inputs
        )
        seen = np.asarray(everywhere[::TIMES], np.float32)
        said = np.asarray(
            followed(layers, seen, curve[::TIMES].astype(np.float32), everywhere.astype(np.float32))
        ).astype(float)
        theory = foretold(said[0], everywhere[::TIMES].astype(float), curve[::TIMES], everywhere)
        off, off_theory = ((said - curve) ** 2), ((theory - curve) ** 2)
        fast = np.abs(np.fft.rfft(said[-1, ::TIMES] - curve[::TIMES]))[11:]
        rows.append(
            {
                "the network sees": name,
                "curve": number,
                "error on the points shown": off[-1, ::TIMES].mean(),
                "foretold": off_theory[-1, ::TIMES].mean(),
                "error between them": off[-1, between].mean(),
                "foretold between": off_theory[-1, between].mean(),
                "left of the fastest third": (fast**2).mean(),
            }
        )
        learned_curves[name, number] = {
            "curve": curve,
            "said": said[-1],
            "shown": off[:, ::TIMES].mean(1),
            "shown, foretold": off_theory[:, ::TIMES].mean(1),
        }
curve_runs = pd.DataFrame(rows)
curve_runs.groupby("the network sees", sort=False).mean().drop(columns="curve")
