# @name Lookups in B-trees, learned indexes and plain tables
# @timeout 3600
PAGES = (32, 64, 128, 256, 512)
EACH = (20_000, 4_000, 2_000, 1_000)
BITS = range(8, 23, 2)
LOOKUPS = {"one at a time": True, "overlapping": False}


def picked(some, models, apart):
    """For each size the fastest first model, on other lookups than those that count."""
    tried = side_by_side(models, some, 1, apart, rounds=3).median()
    names = [min((n for n in models if n[1] == each), key=tried.get) for each in EACH]
    return {f"{kind}, {each:,} keys a model": models[kind, each] for kind, each in names}


firsts, rounds, sizes = {}, {}, {}
for name, some in keys.items():
    trees = {f"{page} keys a page": (in_tree, b_tree(some, page)) for page in PAGES}
    tables = {f"{bits} leading bits": (in_table, plain_table(some, bits)) for bits in BITS}
    for kind in FIRST:
        firsts[name, kind] = first_model(kind, some)
    models = {
        (kind, each): (in_learned, learned(some, kind, firsts[name, kind], each))
        for each in EACH
        for kind in FIRST
    }
    for lookups, apart in LOOKUPS.items():
        finders = {
            (sort, which): one
            for sort, some_of in (
                ("B-tree", trees),
                ("learned", picked(some, models, apart)),
                ("plain table", tables),
            )
            for which, one in some_of.items()
        }
        rounds[name, lookups] = side_by_side(finders, some, 2, apart)
        sizes[name, lookups] = {one: megabytes(index) for one, (_, index) in finders.items()}

speeds = pd.DataFrame(
    [
        (name, lookups, sort, which, sizes[name, lookups][sort, which], ns)
        for (name, lookups), timed in rounds.items()
        for (sort, which), ns in timed.median().items()
    ],
    columns=["keys", "lookups", "index", "which", "MB", "ns"],
)


def fastest(name, index, lookups="one at a time", at_most=np.inf):
    """The fastest index of a sort, perhaps only among those up to a size."""
    some = speeds[(speeds["keys"] == name) & (speeds["lookups"] == lookups)]
    some = some[(some["index"] == index) & (some["MB"] <= at_most)]
    return some.loc[some["ns"].idxmin()]


speeds.pivot(index=["keys", "index", "which", "MB"], columns="lookups", values="ns").round(
    0
).reset_index()
