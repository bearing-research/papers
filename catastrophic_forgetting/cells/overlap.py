# @name Do two tasks use the same weights?
# @timeout 1800
DEEP = (784, 100, 100, 100, 100, 100, 100, 10)


def shared(job):
    """1 where two tasks lean on the same weights of a layer, 0 where on different ones."""
    side, seed = job
    both = shuffled(digits, 2, side=side, seed=seed)
    _, layers = learn(both, 0.1, keep="important", strength=30, epochs=8, sizes=DEEP)
    fishers = [
        cut(importance(layers, view(t["test"][0][:5000], t["order"]), DEEP), DEEP) for t in both
    ]
    rows = []
    for depth in range(6):
        roots = []
        for fisher in fishers:
            flat = np.concatenate([part.ravel() for part in fisher[depth]]).astype(float)
            roots.append(np.sqrt(flat / flat.sum()))
        rows.append((f"{side} x {side}", depth + 1, 1 - ((roots[0] - roots[1]) ** 2).sum() / 2))
    return rows


squares = [(side, seed) for side in (8, 26) for seed in range(2)]
overlap = (
    pd.DataFrame(
        [row for rows in side_by_side(shared, squares) for row in rows],
        columns=["square", "layer", "shared"],
    )
    .groupby(["layer", "square"])["shared"]
    .mean()
    .unstack()
)
overlap.join(PAPER_OVERLAP.add_prefix("paper, ")).round(2).reset_index()
