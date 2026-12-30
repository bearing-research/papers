# @name Hash with a model
# @timeout 3600
PER_MODEL = 2_000


@njit
def mixed(x):
    """MurmurHash3's last step, which spreads any numbers as if at random."""
    x = np.uint64(x)
    x = (x ^ (x >> np.uint64(33))) * np.uint64(0xFF51AFD7ED558CCD)
    x = (x ^ (x >> np.uint64(33))) * np.uint64(0xC4CEB9FE1A85EC53)
    return x ^ (x >> np.uint64(33))


@njit
def conflicts_at_random(keys):
    """The share of keys that find their slot taken, with as many slots as keys."""
    taken = np.zeros(len(keys), np.bool_)
    for key in keys:
        taken[int(mixed(key) % np.uint64(len(keys)))] = True
    return 1 - taken.sum() / len(keys)


@njit
def conflicts_of(index, keys):
    """The slot is the place of the key among all. Keys after the last one seen can go on where
    the last line leads."""
    taken = np.zeros(len(keys), np.bool_)
    kind, w, lines = index[0], index[1], index[2]
    for key in keys:
        x = float(key)
        j = chosen(kind, w, x, len(lines))
        at = lines[j, 0] + lines[j, 1] * x
        taken[int(min(max(at, 0.0), len(keys) - 1.0))] = True
    return 1 - taken.sum() / len(keys)


def hashed(name, some, seen):
    """Learn from the first keys, and place all of them."""
    known = some[:seen]
    tried = {}
    for kind in FIRST:
        w = first_model(kind, known)
        lines = second_models(FIRST.index(kind), w, known, seen // PER_MODEL)
        tried[kind] = conflicts_of((FIRST.index(kind), w, lines), some)
    kind = min(tried, key=tried.get)
    at_random = conflicts_at_random(some)
    return {
        "keys": name,
        "random hash, %": 100 * at_random,
        "learned hash, %": 100 * tried[kind],
        "fewer, %": 100 * (1 - tried[kind] / at_random),
        "first model": kind,
    }


def as_the_paper_made_them(draws=190_000_000, largest=10**9, parts=19):
    """Log-normal numbers, scaled to whole numbers up to a billion. Most come up many times."""

    def drawn():
        for seed in range(parts):
            yield np.exp(np.random.default_rng(seed).normal(0, 2, draws // parts))

    scale = largest / max(part.max() for part in drawn())
    seen = np.zeros(largest + 1, bool)
    for part in drawn():
        seen[(part * scale).astype("i8")] = True
    return np.flatnonzero(seen)


times_seen, crowded = keys["edit times"], as_the_paper_made_them()
hashes = pd.DataFrame(
    [
        hashed(name, keys[name], len(keys[name]))
        for name in ("longitudes", "edit times", "log-normal")
    ]
    + [
        hashed("log-normal, up to a billion", crowded, len(crowded)),
        hashed("edit times, last tenth not seen", times_seen, len(times_seen) * 9 // 10),
    ]
).set_index("keys")
# How many of the keys follow the one before them with nothing between.
hashes["next to another key, %"] = [
    100 * (np.diff(some) == 1).mean()
    for some in (*[keys[name] for name in hashes.index[:3]], crowded, times_seen)
]
hashes.round(1).reset_index()
