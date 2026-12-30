# @name How long they take, on one core
import time

from scipy.spatial.distance import cdist


def seconds(work, times=3):
    """The shortest of a few tries."""
    taken = []
    for _ in range(times):
        start = time.perf_counter()
        work()
        taken.append(time.perf_counter() - start)
    return min(taken)


def every_pair(table, asked=200):
    """Compare each row with every other. The time is measured for some rows and scaled up."""
    x = same_spread(table)
    some = x[np.random.default_rng(0).choice(len(x), asked, replace=False)]

    def work():
        for part in np.array_split(some, 4):
            np.partition(cdist(part, x), 5, axis=1)[:, :6].mean(axis=1)

    return seconds(work) * len(x) / asked


http = tables["Http"][0]
mixed = http[np.random.default_rng(0).permutation(len(http))]
growth = pd.DataFrame(
    [
        {"rows": rows, "seconds": seconds(lambda part=mixed[:rows]: isolation(part, 0))}
        for rows in (len(http) // 8, len(http) // 4, len(http) // 2, len(http))
    ]
)
power = np.polyfit(np.log(growth["rows"]), np.log(growth["seconds"]), 1)[0]

large = [name for name, (x, _) in tables.items() if len(x) > 1_000]
timed = pd.DataFrame(
    [
        {
            "table": name,
            "rows": len(tables[name][0]),
            "isolation forest, s": seconds(lambda x=tables[name][0]: isolation(x, 0)),
            "scikit-learn's, s": seconds(lambda x=tables[name][0]: library(x, 0)),
            "every pair of rows, s": every_pair(tables[name][0]),
            "k-d tree, s": seconds(lambda x=tables[name][0]: distance(x, jobs=1, search="kd_tree")),
        }
        for name in large
    ]
).set_index("table")
timed.round(2).reset_index()
