# @name The average of two networks
SHARES = np.linspace(-0.2, 1.2, 29)


def taught_alone(net, mine, rng, passes=20):
    """A copy that learns from 600 digits only: batches of 50, steps of 0.1, as in the paper."""
    order = np.stack([[rng.permutation(mine) for _ in range(passes)]])
    return at_clients(net, digits, names, order, 50, 0.1)


mix_rows = []
for pair in range(3):
    rng = np.random.default_rng(pair)
    first, second = rng.permutation(len(digits))[:1200].reshape(2, 600)
    for start in ("their own", "the same"):
        other = fresh(10 * pair + (start == "their own"))
        one = taught_alone(fresh(10 * pair), first, rng)
        two = taught_alone(other, second, rng)
        for share in SHARES.astype(np.float32):
            loss, _ = judged(share * one + (1 - share) * two, digits, names)
            mix_rows.append({"start from": start, "pair": pair, "share": share, "loss": loss})
mixes = pd.DataFrame(mix_rows)
mixes["share"] = mixes["share"].round(2)
mixes[mixes["share"].isin([0, 0.5, 1])].pivot_table(
    index=["start from", "pair"], columns="share", values="loss"
).reset_index()
