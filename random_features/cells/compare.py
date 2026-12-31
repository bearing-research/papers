# @name As good as the kernel, and how much faster?
# @timeout 7200
from time import perf_counter

ROWS = 20000  # the exact machine keeps a table of all pairs, so for forests it gets this many


def one_machine(name, way, seed=0):
    x, y, new_x, new_y = DATA[name]
    if name == "forests":
        x, y = x[:ROWS], y[:ROWS]
    setting = best[name, way]
    start = perf_counter()
    learned = machine(name, way, setting["width"], setting["hold"], seed).fit(x, y)
    middle = perf_counter()
    said = learned.predict(new_x[:2000])
    end = perf_counter()
    rest = learned.predict(new_x[2000:10000])
    said = np.concatenate([said, rest])
    return {
        "data": name,
        "rows": len(x),
        "machine": way,
        "error": error(name, said, new_y[: len(said)]),
        "seconds to learn": middle - start,
        "microseconds a new row": 1e6 * (end - middle) / 2000,
    }


# One after the other and on one processor, so that the times can be compared.
with threadpool_limits(1):
    one_machine("computer use", "waves")
    runs = pd.DataFrame(
        [
            one_machine(name, way, seed)
            for name in DATA
            for way in WAYS
            for seed in range(1 if way.startswith("exact") else 5)
        ]
    )
table = runs.groupby(["data", "rows", "machine"], sort=False).mean().reset_index()
table.round({"error": 2, "seconds to learn": 2, "microseconds a new row": 1})
