# @name All 82,115 nouns in a few dimensions
# @timeout 14400
# The ball, flat space kept inside a ball of the same size as the paper's numbers seem to come from,
# flat space let free, and flat space with a shift. Steps and rounds were chosen on short trials.
# Each place is judged on 5,000 nouns drawn by chance.
from concurrent.futures import ThreadPoolExecutor

SPACES = {
    "ball": (BALL, RIM, 0.15),
    "flat, kept in": (FLAT, 1.0, 0.3),
    "flat, free": (FLAT, 1e9, 0.1),
    "flat with a shift": (SHIFTED, 1e9, 0.01),
}
RUNS = {
    ("ball", 5): 1500,
    ("flat with a shift", 5): 1500,
    ("ball", 10): 600,
    ("ball", 50): 300,
    ("flat, free", 50): 300,
    ("flat, free", 10): 300,
    ("flat, free", 5): 300,
    ("flat with a shift", 10): 600,
    ("flat, kept in", 200): 100,
    ("flat, kept in", 10): 100,
    ("flat, kept in", 5): 100,
}
begins = starts_of(links, len(words))
judged_on = np.random.default_rng(0).choice(np.flatnonzero(np.diff(begins)), 5000, replace=False)


def placed(run):
    space, factors = run
    kind, most, size = SPACES[space]
    return embed(kind, links, len(words), size, factors, RUNS[run], most=most)


with ThreadPoolExecutor(4) as pool:
    noun_places = dict(zip(RUNS, pool.map(placed, RUNS), strict=True))
    found = pool.map(
        lambda run: rebuilt(SPACES[run[0]][0], links, begins, *noun_places[run], judged_on), RUNS
    )
noun_runs = pd.DataFrame(
    [(*run, RUNS[run], *scores) for run, scores in zip(RUNS, found, strict=True)],
    columns=["space", "dimensions", "rounds", "MAP", "mean rank"],
).sort_values(["dimensions", "space"], ignore_index=True)
noun_runs
