# @name Credit for a maximum
def max_shap(x, black):
    """Shapley's values for the largest of a list, when an input that is not known has the value
    `black`. At each height, the answer stays below it only if every input that reaches it alone
    when known is unknown, and every one that reaches it alone when unknown is known. Who is to
    thank for that is a matter of counting, so no sets have to be tried."""
    values = np.zeros(len(x))
    levels = np.unique(np.concatenate([x, black]))
    for low, high in zip(levels, levels[1:], strict=False):
        when_known, when_not = x >= high, black >= high
        if (when_known & when_not).any():
            continue  # One of them is always this high.
        a, b = int(when_known.sum()), int(when_not.sum())
        whole = factorial(a + b)
        if a:
            values[when_known] += (high - low) * factorial(a - 1) * factorial(b) / whole
        if b:
            values[when_not] -= (high - low) * factorial(a) * factorial(b - 1) / whole
    return values


def timed(work, *given):
    """The answer, and the shortest of five times in milliseconds."""
    took = []
    for _ in range(5):
        began = perf_counter()
        answer = work(*given)
        took.append(perf_counter() - began)
    return answer, 1000 * min(took)


rows = []
for count in (3, 5, 8, 10, 12, 15):
    draw = np.random.default_rng(count)
    x, black = draw.normal(size=(2, count))
    fast, quick_time = timed(max_shap, x, black)
    sure, slow_time = timed(
        exactly, lambda sets, x=x, black=black: np.where(sets == 1, x, black).max(axis=1), count
    )
    rows.append(
        {
            "inputs": count,
            "largest difference": np.abs(fast - sure).max(),
            "Max SHAP, ms": quick_time,
            "every set, ms": slow_time,
        }
    )
largest = pd.DataFrame(rows)
largest
