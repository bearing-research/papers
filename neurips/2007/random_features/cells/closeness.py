# @name How close do they come to the kernel?
import matplotlib.pyplot as plt

plt.style.use("strata")
COUNTS = (10, 30, 100, 300, 1000, 3000, 10000)


def misses(repeats=5, pairs=2000):
    """The largest miss over 2,000 pairs of rows on computer use, for ever more features."""
    x = DATA["computer use"][0]
    one, two = x[:pairs], x[pairs : 2 * pairs]
    far = {Fourier: ((one - two) ** 2).sum(axis=1), Binning: np.abs(one - two).sum(axis=1)}
    out = []
    for kind, name in ((Fourier, "waves"), (Binning, "grids")):
        width = 1 / np.median(far[kind])
        for count in COUNTS:
            for seed in range(repeats):
                features = kind(x.shape[1], count, width, seed)
                if kind is Binning:
                    both = features(np.concatenate([one, two])).tocsr()
                    said = np.asarray(both[:pairs].multiply(both[pairs:]).sum(axis=1)).ravel()
                else:
                    said = (features(one) * features(two)).sum(axis=1)
                miss = np.abs(said - np.exp(-width * far[kind])).max()
                out.append({"features": name, "count": count, "largest miss": miss})
    return pd.DataFrame(out)


close = misses().groupby(["features", "count"])["largest miss"].mean().reset_index()
falls = {
    name: np.polyfit(np.log(some["count"]), np.log(some["largest miss"]), 1)[0]
    for name, some in close.groupby("features")
}


def draw_close(rows):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name, some in rows.groupby("features", sort=False):
        ax.loglog(some["count"], some["largest miss"], marker="o", label=name)
    ax.loglog(COUNTS, 3 / np.sqrt(COUNTS), color="0.6", ls=":", label="one over the square root")
    ax.set_xlabel("number of features")
    ax.set_ylabel("largest miss over 2,000 pairs")
    ax.set_title("More features, closer to the kernel")
    ax.legend()
    return fig


draw_close(close)
