# @name Wipe the network from the top down
# @timeout 7200
# The layers are filled with chance numbers from the last one down, as wide as those they replace
# (none beyond twice the width, as in the paper), and each map is asked about the same answer.
STAGES = {
    "nothing": (),
    "last layer": ("fc",),
    "and the last block": ("Mixed_7c",),
    "and the two before it": ("Mixed_7b", "Mixed_7a"),
    "and the five before those": ("Mixed_6e", "Mixed_6d", "Mixed_6c", "Mixed_6b", "Mixed_6a"),
    "everything": ("Mixed_5", "Conv2d"),
}


def wiped(weights, starts, seed):
    """The same network with the layers whose names start like one of `starts` redrawn."""
    out = dict(weights)
    for number, layer in enumerate(sorted(weights)):
        if layer.startswith(tuple(starts)):
            filters, shift = weights[layer]
            key = jax.random.fold_in(jax.random.key(seed), number)
            drawn = jax.random.truncated_normal(key, -2, 2, filters.shape)
            out[layer] = (filters.std() * drawn / 0.88, jnp.zeros_like(shift))
    return out


@jax.jit
def maps_of_photo(weights, photo, asked):
    return all_maps(
        lambda x, guided: body(weights, x, guided),
        lambda maps: top(weights, maps)[:, asked],
        photo[None],
        -jnp.ones_like(photo)[None],
        jax.random.key(0),
    )


def sobel(photo):
    """How sharply the brightness changes at each point, by the usual 3 by 3 filters."""
    gray = np.pad(photo.mean(2), 1, mode="edge")
    down = gray[2:] - gray[:-2]
    across = gray[:, 2:] - gray[:, :-2]
    down = down[:, :-2] + 2 * down[:, 1:-1] + down[:, 2:]
    across = across[:-2] + 2 * across[1:-1] + across[2:]
    return np.hypot(down, across)[..., None]


rows, shown_maps, photo_maps = [], {}, {}
for stage in STAGES:
    so_far = [name for s in list(STAGES)[: list(STAGES).index(stage) + 1] for name in STAGES[s]]
    weights = wiped(taught, so_far, 1) if so_far else taught
    for number, (photo, asked) in enumerate(zip(photos, guesses, strict=True)):
        found = {k: np.asarray(v[0]) for k, v in maps_of_photo(weights, photo, int(asked)).items()}
        if stage == "nothing":
            photo_maps[number] = found
        for how, marks in found.items():
            first = photo_maps[number][how]
            rows.append(
                {
                    "wiped": stage,
                    "map": how,
                    "photo": int(surest[number]) + 1,
                    "with signs": alike(first, marks, True),
                    "without": alike(first, marks, False),
                    "like edges": alike(marks, sobel(photo), False),
                }
            )
            if number == SHOWN:
                shown_maps[stage, how] = np.abs(marks).sum(-1)
wiped_runs = pd.DataFrame(rows)
print(
    f"{wiped_runs['without'].isna().sum()} of {len(wiped_runs)} maps could not be compared, being blank"
)
wiped_means = wiped_runs.groupby(["wiped", "map"], sort=False)[["with signs", "without"]].mean()
wiped_means.unstack("wiped")
