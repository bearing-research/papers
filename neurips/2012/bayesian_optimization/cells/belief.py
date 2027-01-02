# @name What to believe between the tries
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.stats import norm

# A belief is a Gaussian process. Its own settings are in one list, as logarithms: how far apart
# two tries still have to do with each other, in each direction, how large the swings are, how much
# is noise, and then the average. All tries are scaled to between 0 and 1, and all results to an
# average of 0 and a spread of 1.


def alike(a, b, lengths, kernel):
    square = (((a[:, None] - b[None]) / lengths) ** 2).sum(axis=2)
    if kernel == "squared exponential":
        return np.exp(-square / 2)
    far = np.sqrt(5 * square)  # Matern 5/2
    return (1 + far + 5 * square / 3) * np.exp(-far)


def settle(settings, x, kernel):
    """The belief's table of how alike all tries are, as a triangle."""
    swing, noise = np.exp(settings[-3]), np.exp(settings[-2])
    table = swing * alike(x, x, np.exp(settings[:-3]), kernel)
    return np.linalg.cholesky(table + (noise + 1e-6) * np.eye(len(x)))


def how_likely(settings, x, y, kernel):
    """The log of how well these settings fit what was seen, and how plausible they are at all."""
    lengths, swing, noise, average = settings[:-3], settings[-3], settings[-2], settings[-1]
    if lengths.max() > np.log(2) or lengths.min() < -5 or abs(average) > 3 or noise < -14:
        return -np.inf
    if noise > 0 or abs(swing) > 7:
        return -np.inf
    try:
        half = settle(settings, x, kernel)
    except np.linalg.LinAlgError:
        return -np.inf
    off = solve_triangular(half, y - average, lower=True, check_finite=False)
    fit = -0.5 * off @ off - np.log(np.diag(half)).sum()
    # Noise is most likely small (a horseshoe), and the swings about as large as the results'.
    return fit + np.log(np.log1p(0.01 / np.exp(noise))) - 0.5 * swing**2


def first_settings(count):
    return np.append(np.full(count, np.log(0.5)), [0.0, -6.0, 0.0])


def slice_once(settings, x, y, kernel, draw):
    """Slice sampling: move each setting in turn to another that is about as plausible."""
    settings = settings.copy()
    here = how_likely(settings, x, y, kernel)
    for one in draw.permutation(len(settings)):
        level = here + np.log(draw.random())
        low = settings[one] - draw.random()
        high = low + 1

        def at(value, one=one):
            trial = settings.copy()
            trial[one] = value
            return how_likely(trial, x, y, kernel)

        for _ in range(8):
            if at(low) <= level:
                break
            low -= 1
        for _ in range(8):
            if at(high) <= level:
                break
            high += 1
        while True:
            value = draw.uniform(low, high)
            there = at(value)
            if there > level:
                settings[one], here = value, there
                break
            if value < settings[one]:
                low = value
            else:
                high = value
    return settings


LOW, HIGH = (-5.0, -7.0, -14.0, -3.0), (np.log(2), 7.0, 0.0, 3.0)


def slope_too(settings, x, y, kernel):
    """Less of `how_likely` is better here, and its slope along each setting comes with it."""
    lengths, swing, noise, average = np.exp(settings[:-3]), *np.exp(settings[-3:-1]), settings[-1]
    apart = ((x[:, None] - x[None]) / lengths) ** 2
    table = swing * alike(x, x, lengths, kernel)
    half = np.linalg.cholesky(table + (noise + 1e-6) * np.eye(len(x)))
    back = cho_solve((half, True), np.eye(len(x)), check_finite=False)
    pull = back @ (y - average)
    each = np.outer(pull, pull) - back
    if kernel == "squared exponential":
        falls = table
    else:
        far = np.sqrt(5 * apart.sum(axis=2))
        falls = swing * 5 / 3 * (1 + far) * np.exp(-far)
    small = 0.01 / noise
    slope = np.empty(len(settings))
    slope[:-3] = 0.5 * np.einsum("ij,ij,ijk->k", each, falls, apart)
    slope[-3] = 0.5 * (each * table).sum() - settings[-3]
    slope[-2] = 0.5 * noise * np.trace(each) - small / (1 + small) / np.log1p(small)
    slope[-1] = pull.sum()
    fit = -0.5 * (y - average) @ pull - np.log(np.diag(half)).sum()
    return -(fit + np.log(np.log1p(small)) - 0.5 * settings[-3] ** 2), -slope


def settings_for(x, y, kernel, averaged, last, draw):
    """Ten plausible settings, or the single best ones, found from six places."""
    if averaged:
        found, now = [], last
        for _ in range(10):
            now = slice_once(now, x, y, kernel, draw)
            found.append(now)
        return found
    sides = x.shape[1]
    low, high = (np.append(np.full(sides, one[0]), one[1:]) for one in (LOW, HIGH))
    found = [
        minimize(
            slope_too,
            begin,
            (x, y, kernel),
            "L-BFGS-B",
            jac=True,
            bounds=list(zip(low, high, strict=True)),
        )
        for begin in (last, first_settings(sides), *draw.uniform(low, high, (4, sides + 3)))
    ]
    return [min(found, key=lambda one: one.fun).x]


def foretell(settings, x, y, new, kernel):
    """The middle and the spread of what is believed of new tries."""
    half = settle(settings, x, kernel)
    swing, average = np.exp(settings[-3]), settings[-1]
    across = swing * alike(x, new, np.exp(settings[:-3]), kernel)
    middle = average + across.T @ cho_solve((half, True), y - average, check_finite=False)
    known = solve_triangular(half, across, lower=True, check_finite=False)
    return middle, np.sqrt(np.maximum(swing - (known**2).sum(axis=0), 1e-12))


def expected_gain(middle, spread, best):
    """By how much a try is expected to beat the best so far."""
    z = (best - middle) / spread
    return spread * (z * norm.cdf(z) + norm.pdf(z))


def gain_of(new, x, y, found, kernel, waiting=None, draw=None, seconds=None):
    """The expected gain of each new try, averaged over the settings. Tries that still run are
    given made-up results that fit the belief, five times over. With the logs of how long tries
    took, it is the gain per second."""
    total = np.zeros(len(new))
    for settings in found:
        if waiting is None or not len(waiting):
            total += expected_gain(*foretell(settings, x, y, new, kernel), y.min())
            continue
        for _ in range(5):
            seen_x, seen_y = x, y
            for one in waiting:
                middle, spread = foretell(settings, seen_x, seen_y, one[None], kernel)
                seen_x = np.vstack([seen_x, one])
                seen_y = np.append(seen_y, draw.normal(middle[0], spread[0]))
            total += expected_gain(*foretell(settings, seen_x, seen_y, new, kernel), seen_y.min())
    if seconds is not None:
        logs, scale = (seconds - seconds.mean()) / seconds.std(), seconds.std()
        fitted = settings_for(x, logs, kernel, False, first_settings(x.shape[1]), draw)[0]
        total /= np.exp(scale * foretell(fitted, x, logs, new, kernel)[0])
    return total
