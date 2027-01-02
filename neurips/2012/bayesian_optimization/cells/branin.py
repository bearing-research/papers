# @name A hilly function with three lowest points
# @timeout 7200


def branin(one):
    """Branin and Hoo's function. Its lowest value is 0.398."""
    a, b = 15 * one[0] - 5, 15 * one[1]
    hill = (b - 5.1 / (4 * np.pi**2) * a**2 + 5 / np.pi * a - 6) ** 2
    return hill + 10 * (1 - 1 / (8 * np.pi)) * np.cos(a) + 10, 1.0


def so_far(way, play, tries, seed, sides, places=None):
    """The best result after each try."""
    with threadpool_limits(1):
        y, seconds = search(way, play, tries, seed, sides, places)
    return np.minimum.accumulate(y), np.cumsum(seconds)


def many(ways, runs, *given):
    """Every way, from as many starts, side by side."""
    jobs = [(name, seed) for name in ways for seed in range(runs)]
    found = Parallel(4)(
        delayed(so_far)(ways[name], given[0], given[1], s, *given[2:]) for name, s in jobs
    )
    return {name: [f for (n, _), f in zip(jobs, found, strict=True) if n == name] for name in ways}


hills = many(WAYS, 100, branin, 50, 2)
hill_bests = {name: np.array([best for best, _ in found]) for name, found in hills.items()}
pd.DataFrame(
    [
        {"way": name} | {f"after {n} tries": best[:, n - 1].mean() for n in (5, 10, 20, 30, 50)}
        for name, best in hill_bests.items()
    ]
).round(3)
