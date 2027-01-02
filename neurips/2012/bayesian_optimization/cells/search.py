# @name Ways to search
from typing import NamedTuple


class Way(NamedTuple):
    """How the next try is chosen."""

    averaged: bool = True  # over the belief's own settings, or with the single best ones
    kernel: str = "Matern 5/2"
    at_once: int = 1
    per_second: bool = False
    other: str = ""  # "by chance" or "tree" for a search without such a belief


WAYS = {
    "GP, averaged": Way(),
    "GP, best guess": Way(averaged=False),
    "tree-Parzen": Way(other="tree"),
    "by chance": Way(other="by chance"),
}


def parzen(points, new):
    """A hill on each point, as wide as the way to its neighbours, and a flat part."""
    density = np.zeros(len(new))
    for one in range(points.shape[1]):
        centers = np.append(points[:, one], 0.5)
        order = centers.argsort()
        ends = np.concatenate([[0], centers[order], [1]])
        wide = np.empty(len(centers))
        wide[order] = np.maximum(np.diff(ends)[:-1], np.diff(ends)[1:])
        wide = np.clip(wide, 1 / min(100, 1 + len(centers)), 1)
        wide[-1] = 1
        inside = norm.cdf((1 - centers) / wide) - norm.cdf(-centers / wide)
        hills = norm.pdf((new[:, one][:, None] - centers) / wide) / wide / inside
        density += np.log(hills.mean(axis=1))
    return density, (centers, wide)


def tree_try(x, y, draw):
    """Bergstra and others' method: split the tries into the best and the rest, and of 24 draws
    from the best take the one that is most typical of them against the rest."""
    good = int(np.ceil(0.25 * np.sqrt(len(y))))
    order = y.argsort()
    best, rest = x[order[:good]], x[order[good:]]
    new = np.empty((24, x.shape[1]))
    for one in range(x.shape[1]):
        centers, wide = parzen(best[:, [one]], new[:, :1] * 0 + 0.5)[1]
        which = draw.integers(0, len(centers), 24)
        drawn = draw.normal(centers[which], wide[which])
        while (out := (drawn < 0) | (drawn > 1)).any():
            drawn[out] = draw.normal(centers[which], wide[which])[out]
        new[:, one] = drawn
    return new[(parzen(best, new)[0] - parzen(rest, new)[0]).argmax()]


def search(way, play, tries, seed, sides, places=None):
    """Look for the lowest result of `play`, which takes a try between 0 and 1 in each direction
    and gives its result and the seconds it took. With `places`, only those may be tried. Gives
    all results and seconds in the order of the tries."""
    draw = np.random.default_rng(seed)
    x, y, seconds = np.empty((0, sides)), np.empty(0), np.empty(0)
    settings = first_settings(sides)

    def snap(one):
        """The nearest place that may be tried and was not."""
        if places is None:
            return one
        away = ((places - one) ** 2).sum(axis=1)
        for old in x:
            away[(places == old).all(axis=1)] = np.inf
        return places[away.argmin()]

    def by_chance():
        """Anywhere, or with `places` any that was not tried, each as likely as the others."""
        if places is None:
            return draw.random(sides)
        tried = (places[:, None] == x[None]).all(axis=2).any(axis=1)
        return draw.choice(places[~tried])

    def add(batch):
        nonlocal x, y, seconds
        for one in batch:
            result, took = play(one)
            x, y, seconds = np.vstack([x, one]), np.append(y, result), np.append(seconds, took)

    for _ in range(min(20 if way.other == "tree" else 2, tries)):
        add([by_chance()])
    while len(y) < tries:
        if way.other == "by chance":
            add([by_chance()])
            continue
        if way.other == "tree":
            add([snap(tree_try(x, y, draw))])
            continue
        scaled = (y - y.mean()) / (y.std() + 1e-12)
        found = settings_for(x, scaled, way.kernel, way.averaged, settings, draw)
        settings = found[-1]
        batch = np.empty((0, sides))
        for _ in range(min(way.at_once, tries - len(y))):
            know = {"waiting": batch, "draw": draw}
            if way.per_second:
                know["seconds"] = np.log(seconds)
            if places is None:
                near = np.clip(x[y.argmin()] + 0.05 * draw.normal(size=(200, sides)), 0, 1)
                new = np.vstack([draw.random((1000, sides)), near])
                top = new[gain_of(new, x, scaled, found, way.kernel, **know).argmax()]
                new = np.clip(top + 0.01 * draw.normal(size=(200, sides)), 0, 1)
                new[0] = top
            else:
                tried = np.vstack([x, batch])
                left = ~(places[:, None] == tried[None]).all(axis=2).any(axis=1)
                new = places[left]
                if len(new) > 1000:
                    new = new[draw.choice(len(new), 1000, replace=False)]
            gains = gain_of(new, x, scaled, found, way.kernel, **know)
            batch = np.vstack([batch, new[gains.argmax()]])
        add(batch)
    return y, seconds
