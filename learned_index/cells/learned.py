# @name The learned index
UNITS, STEPS = 16, 4000


@fast
def line(w, x):
    return w[0] + w[1] * x


@fast
def curve(w, x):
    """A regression on the key, its square, its cube and its log."""
    x *= w[6]
    return w[0] + x * (w[1] + x * (w[2] + x * w[3])) + w[4] * np.log(w[5] + x)


@njit(_nrt=False, forceinline=True, fastmath=True)
def network(w, x):
    x *= w[3 * UNITS + 1]
    total = w[3 * UNITS]
    for i in range(UNITS):
        total += w[2 * UNITS + i] * max(0.0, w[i] * x + w[UNITS + i])
    return total


@fast
def network_on_log(w, x):
    return network(w, np.log(x * w[3 * UNITS + 2] + 1.0))


FIRST = ("line", "curve", "network", "network on log")


@fast
def first_guess(kind, w, x):
    """The share of the keys below x, by the first model."""
    if kind == 0:
        return line(w, x)
    if kind == 1:
        return curve(w, x)
    return network(w, x) if kind == 2 else network_on_log(w, x)


def adam(slopes, parts, rate):
    """Adam's steps, each smaller than the last."""
    mean, square = [np.zeros_like(p) for p in parts], [np.zeros_like(p) for p in parts]
    for t in range(1, STEPS + 1):
        for p, g, m, s in zip(parts, slopes(), mean, square, strict=True):
            m += 0.1 * (g - m)
            s += 0.001 * (g * g - s)
            step = m / (1 - 0.9**t) / (np.sqrt(s / (1 - 0.999**t)) + 1e-9)
            p -= rate * (1 - t / STEPS) * step


def fitted_network(x, y):
    """A layer of 16 units, trained on 4,096 keys spread evenly over the places."""
    rng = np.random.default_rng(0)
    scale = 1 / x[-1]
    x = x * scale
    steep, bend = np.full(UNITS, 4.0), -4 * rng.uniform(0, 1, UNITS)
    weight, start = rng.normal(0, 0.1, UNITS), np.zeros(1)

    def slopes():
        out = np.maximum(0, x[:, None] * steep + bend)
        off = out @ weight + start[0] - y
        back = off[:, None] * (out > 0) * weight
        return (
            (back * x[:, None]).mean(0),
            back.mean(0),
            off @ out / len(x),
            off.mean(keepdims=True),
        )

    adam(slopes, [steep, bend, weight, start], 0.01)
    return np.array([*steep, *bend, *weight, start[0], scale])


def first_model(kind, keys):
    """Learn from a sample which share of the keys lies below a key."""
    at = np.linspace(0, len(keys) - 1, 4096 if "network" in kind else 1_000_000).astype(int)
    x, y = keys[at].astype(float), at / len(keys)
    if kind == "line":
        slope, start = np.polyfit(x, y, 1)
        return np.array([start, slope])
    if kind == "network":
        return fitted_network(x, y)
    if kind == "network on log":
        finest = 1e12 / x[-1]
        return np.append(fitted_network(np.log(x * finest + 1), y), finest)
    z = x / x[-1]
    terms = np.stack([np.ones_like(z), z, z**2, z**3, np.log(1e-12 + z)], axis=1)
    return np.array([*np.linalg.lstsq(terms, y, rcond=None)[0], 1e-12, 1 / x[-1]])


@fast
def chosen(kind, w, x, models):
    """The first model's guess says which model of the second stage to ask."""
    return int(min(max(first_guess(kind, w, x) * models, 0.0), models - 1.0))


@njit
def second_models(kind, w, keys, models):
    """A straight line through the keys that the first model sends to each."""
    count, x_mean, y_mean, xx, xy = [np.zeros(models) for _ in range(5)]
    for i in range(len(keys)):
        x = float(keys[i])
        j = chosen(kind, w, x, models)
        count[j] += 1
        off = x - x_mean[j]
        x_mean[j] += off / count[j]
        y_mean[j] += (i - y_mean[j]) / count[j]
        xx[j] += off * (x - x_mean[j])
        xy[j] += off * (i - y_mean[j])
    lines = np.zeros((models, 2))
    before = 0.0
    for j in range(models):
        if count[j]:
            lines[j, 1] = xy[j] / xx[j] if xx[j] > 0 else 0.0
            before = y_mean[j]
        # A model that got no key says where the last one before it was.
        lines[j, 0] = before - lines[j, 1] * x_mean[j]
    return lines


@fast
def guess(index, places, key):
    kind, w, lines = index[0], index[1], index[2]
    x = float(key)
    j = chosen(kind, w, x, len(lines))
    return j, int(min(max(lines[j, 0] + lines[j, 1] * x, 0.0), places - 1.0))


@njit
def note_errors(index, keys):
    """How far each model is off at most, to either side."""
    errors = index[3]
    for i in range(len(keys)):
        j, at = guess(index, len(keys), keys[i])
        errors[j, 0] = min(errors[j, 0], i - at)
        errors[j, 1] = max(errors[j, 1], i - at)


def learned(keys, kind, w, each):
    """An index of two stages with this many keys to a model of the second."""
    if keys[0] < 0:
        raise ValueError("a first model may take the log of a key: shift the keys above zero")
    models = max(len(keys) // each, 1)
    lines = second_models(FIRST.index(kind), w, keys, models)
    index = FIRST.index(kind), w, lines, np.zeros((models, 2), "i4")
    note_errors(index, keys)
    return index


@fast
def checked(keys, low, high, key, found, search):
    """Search everything if the key lies outside the range, which rounding could bring about."""
    too_far = found == low and found > 0 and keys[found - 1] >= key
    too_near = found == high and found < len(keys) and keys[found] < key
    return search(keys, 0, len(keys), key) if too_far or too_near else found


@fast
def in_learned(index, keys, key, search):
    """Guess the place, and search as far around it as that model is ever off."""
    j, at = guess(index, len(keys), key)
    low, high = max(at + index[3][j, 0], 0), min(at + index[3][j, 1], len(keys))
    return checked(keys, low, high, key, search(keys, low, high, key), search)
