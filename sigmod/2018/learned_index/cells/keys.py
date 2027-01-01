# @name Three sets of keys, and one with a few far away
MADE = 50_000_000


def sorted_keys(values):
    """Whole numbers in order, each once."""
    values = np.sort(values.astype("i8"))
    return values[np.append(True, np.diff(values) > 0)]


rng = np.random.default_rng(0)
places = sorted_keys(np.round((longitudes[~np.isnan(longitudes)] + 180) * 1e7))
drawn = np.exp(rng.normal(0, 2, MADE))
keys = {
    "longitudes": places,
    "edit times": sorted_keys(edits - edits.min()),
    "log-normal": sorted_keys(drawn * (2.0**50 / drawn.max())),
    "longitudes, 100 far away": sorted_keys(np.append(places, rng.integers(10**12, 10**15, 100))),
}
pd.DataFrame(
    [
        {"keys": name, "how many": len(some), "largest": some[-1], "median": some[len(some) // 2]}
        for name, some in keys.items()
    ]
)
