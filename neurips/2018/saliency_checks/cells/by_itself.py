# @name What a map shows with nothing learned at all
# Two of the paper's explanations. First: a picture times anything looks like the picture. Here
# clothes are multiplied with two lots of plain noise. Second: one convolution whose filters are
# drawn by chance already finds edges, since where a photo is flat its outputs are all on or all
# off together. The slope of the sum of its outputs is compared at the sharpest and the flattest
# tenth of the places: is it larger at an edge, and does it vary more around one?
# Black points stay black whatever they are multiplied with, so the first is also counted without.
clothes = small_data["clothes"]["x test"][:PICTURES]
rng = np.random.default_rng(0)
noise_alike = {
    signed: np.mean(
        [alike(x * rng.normal(size=x.shape), x * rng.normal(size=x.shape), signed) for x in clothes]
    )
    for signed in (True, False)
}
not_black = np.mean(
    [
        np.corrcoef(*(ranks(np.abs(x[x > 0] * rng.normal(size=(x > 0).sum()))) for _ in range(2)))[
            0, 1
        ]
        for x in clothes
    ]
)
print(
    f"clothes times noise, without signs: {noise_alike[False]:.2f}, only where not black {not_black:.2f}"
)


def one_layer_map(photo, seed, filters=64):
    """The slope of all outputs of one layer of chance 3 by 3 filters, added up."""
    drawn = jax.random.normal(jax.random.key(seed), (3, 3, 3, filters))
    return np.asarray(
        slope_of(
            lambda x: convolved((drawn, 0.0), x, False).sum((1, 2, 3)), jnp.asarray(photo[None])
        )
    )[0]


def edges_win(values, sharp, flat):
    """The share of pairs of an edge and a flat place in which the edge has the larger value."""
    order = ranks(values[sharp | flat])[sharp[sharp | flat]]
    return (order.sum() - len(order) * (len(order) + 1) / 2) / (sharp.sum() * flat.sum())


def unlike_around(marks):
    """How much a map varies within the 3 by 3 points around each."""
    flat = jnp.asarray(marks.sum(-1))[None, ..., None]
    return np.asarray(pooled(flat**2, "mean", 1) - pooled(flat, "mean", 1) ** 2)[0, ..., 0]


inner = slice(3, -3)
rows = []
for number, photo in enumerate(photos):
    edges = sobel(photo)[inner, inner, 0].ravel()
    sharp, flat = edges >= np.quantile(edges, 0.9), edges <= np.quantile(edges, 0.1)
    marks = one_layer_map(photo, number)
    rows.append(
        {
            "photo": int(surest[number]) + 1,
            "an edge is marked more": edges_win(
                np.abs(marks).sum(-1)[inner, inner].ravel(), sharp, flat
            ),
            "an edge is marked less evenly": edges_win(
                unlike_around(marks)[inner, inner].ravel(), sharp, flat
            ),
        }
    )
edge_runs = pd.DataFrame(rows)
edge_runs
