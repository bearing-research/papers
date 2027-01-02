# @name Does the map that fails find what matters?
# @timeout 7200
# A map says which points matter for an answer. So cut the photo into 13 by 13 tiles, paint over the
# tenth of them that it marks most, each with its own mean color, and see how much less sure the
# network gets. Tiles drawn by chance, and those an edge filter likes best, which knows nothing of
# the network, are painted over as well.
TILE = 23


def tiles_of(values):
    """A page as (tiles down, points, tiles across, points, colors)."""
    return values.reshape(299 // TILE, TILE, 299 // TILE, TILE, -1)


def painted_over(photo, marks, share=0.1):
    strength = tiles_of(np.abs(marks).sum(-1)).sum((1, 3, 4))
    worst = np.argsort(-strength.ravel())[: round(share * strength.size)]
    gone = np.zeros(strength.size, bool)
    gone[worst] = True
    gone = gone.reshape(strength.shape)[:, None, :, None, None]
    tiles = tiles_of(photo)
    return np.where(gone, tiles.mean((1, 3), keepdims=True), tiles).reshape(photo.shape)


share_of = jax.jit(lambda x: jax.nn.softmax(top(taught, body(taught, x))))
rows = []
for number, (photo, asked) in enumerate(zip(photos, guesses, strict=True)):
    marks = {**photo_maps[number], "an edge filter": sobel(photo)}
    for seed in range(10):
        by_tile = np.random.default_rng(100 * number + seed).random((13, 13))
        marks[f"chance {seed}"] = by_tile.repeat(TILE, 0).repeat(TILE, 1)[..., None]
    pages = np.stack([photo, *(painted_over(photo, m) for m in marks.values())])
    before, *after = np.asarray(share_of(jnp.asarray(np.float32(pages))))[:, asked]
    rows += [
        (int(surest[number]) + 1, how.rstrip(" 0123456789"), before, left)
        for how, left in zip(marks, after, strict=True)
    ]
blank_runs = pd.DataFrame(rows, columns=["photo", "painted over by", "share before", "share after"])
blank_runs.groupby("painted over by", sort=False)[["share before", "share after"]].mean()
