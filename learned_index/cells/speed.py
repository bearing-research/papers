# @name Lookups in B-trees, learned indexes and plain tables
# @timeout 3600
PAGES = (32, 64, 128, 256, 512)
EACH = (20_000, 4_000, 2_000, 1_000)
BITS = range(8, 23, 2)
LOOKUPS = {"one at a time": True, "overlapping": False}

firsts, timed = {}, []


def one_row(name, some, sort, which, find, index, lookups):
    took = nanoseconds(find, index, some, 2, LOOKUPS[lookups])
    return name, lookups, sort, which, megabytes(index), took


for name, some in keys.items():
    some = fresh(some)
    for page in PAGES:
        tree = b_tree(some, page)
        for lookups in LOOKUPS:
            timed.append(
                one_row(name, some, "B-tree", f"{page} keys a page", in_tree, tree, lookups)
            )
    for bits in BITS:
        table = plain_table(some, bits)
        for lookups in LOOKUPS:
            timed.append(
                one_row(name, some, "plain table", f"{bits} leading bits", in_table, table, lookups)
            )
    for kind in FIRST:
        firsts[name, kind] = first_model(kind, some)
    for each in EACH:
        built = {kind: learned(some, kind, firsts[name, kind], each) for kind in FIRST}
        for lookups, apart in LOOKUPS.items():
            # The first model is picked on other lookups than those that count.
            tried = {
                kind: nanoseconds(in_learned, index, some, 1, apart, times=2)
                for kind, index in built.items()
            }
            kind = min(tried, key=tried.get)
            which = f"{kind}, {each:,} keys a model"
            timed.append(one_row(name, some, "learned", which, in_learned, built[kind], lookups))

speeds = pd.DataFrame(timed, columns=["keys", "lookups", "index", "which", "MB", "ns"])


def fastest(name, index, lookups="one at a time", at_most=np.inf):
    """The fastest index of a sort, perhaps only among those up to a size."""
    some = speeds[(speeds["keys"] == name) & (speeds["lookups"] == lookups)]
    some = some[(some["index"] == index) & (some["MB"] <= at_most)]
    return some.loc[some["ns"].idxmin()]


speeds.pivot(index=["keys", "index", "which", "MB"], columns="lookups", values="ns").round(
    0
).reset_index()
