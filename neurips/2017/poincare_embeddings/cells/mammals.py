# @name The mammals alone
# @timeout 7200
# The paper's own small tree, which can be learned for as long as it takes: 1,500 rounds (300 with
# 200 dimensions). The best of three step sizes for each space.
mammal = next(n for n, some in enumerate(words) if some[0] == "mammal" and len(above[n]) == 1)
inside = np.array(sorted({mammal} | {low for low, up in links if up == mammal}))
number_of = np.full(len(words), -1)
number_of[inside] = np.arange(len(inside))
mammal_links = number_of[links]
mammal_links = mammal_links[(mammal_links >= 0).all(1)].astype(np.int32)
mammal_begins = starts_of(mammal_links, len(inside))
low_mammals = np.flatnonzero(np.diff(mammal_begins))
PLANS = [
    (space, factors, size)
    for space, sizes in {
        "ball": (0.03, 0.1, 0.3),
        "flat, kept in": (0.01, 0.03, 0.1),
        "flat, free": (0.01, 0.03, 0.1),
        "flat with a shift": (0.01, 0.03, 0.1),
    }.items()
    for factors in (
        (2, 5, 10) if space == "ball" else (5, 10, 200) if "shift" not in space else (5, 10)
    )
    for size in sizes
]


def tried(plan):
    space, factors, size = plan
    kind, most, _ = SPACES[space]
    rounds = 300 if factors == 200 else 1500
    places, shift = embed(kind, mammal_links, len(inside), size, factors, rounds, most=most)
    return places, rebuilt(kind, mammal_links, mammal_begins, places, shift, low_mammals)


with ThreadPoolExecutor(4) as pool:
    tries = dict(zip(PLANS, pool.map(tried, PLANS), strict=True))
mammal_runs = pd.DataFrame(
    [(*plan, *scores) for plan, (_, scores) in tries.items()],
    columns=["space", "dimensions", "step size", "MAP", "mean rank"],
)
mammal_best = mammal_runs.loc[
    mammal_runs.groupby(["space", "dimensions"], sort=False)["MAP"].idxmax()
]
mammal_map = max(
    (plan for plan in PLANS if plan[:2] == ("ball", 2)), key=lambda plan: tries[plan][1][0]
)
mammal_places = tries[mammal_map][0]
mammal_best.reset_index(drop=True)
