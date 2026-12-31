# @name Three walkers, and a step or three
# @timeout 3600
walkers, along = {}, {}
for name, how in {
    "learned to learn": Walks(),
    "learned all places at once": Walks(learns=False),
}.items():
    walkers[name], along[name] = teach_walker(jax.random.key(0), how)
walkers["fresh"] = fresh_walker(jax.random.key(1))


# As in the paper, new places get 40 walks for each step, twice as many as in the learning.
TRIED = Walks(walks=40)


# The other two get the size of their steps that does best after three, at places of their own.
def tuned_walker(weights):
    sizes = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
    ends = {size: float(adapting(weights, TRIED, size, seed=6)[:, 3].mean()) for size in sizes}
    return max(ends, key=lambda size: ends[size] if np.isfinite(ends[size]) else -np.inf)


rows = []
for name, weights in walkers.items():
    size = Walks().step if name == "learned to learn" else tuned_walker(weights)
    after = adapting(weights, TRIED, size).mean(0)
    rows.append(
        {"start": name, "first step": size} | {f"after {n}": float(r) for n, r in enumerate(after)}
    )
rows.append(
    {"start": "the paper's", "first step": 0.1}
    | dict(zip([f"after {n}" for n in range(4)], (-40.41, -11.68, -3.33, -3.23), strict=True))
)
walks = pd.DataFrame(rows)
walks.round(1)
