# @name The more keys, the more it helps?
rows = []
for every in (50, 10, 5, 1):
    some = fresh(keys["log-normal"][::every])
    trees = [b_tree(some, page) for page in PAGES]
    models = [learned(some, kind, firsts["log-normal", kind], 1_000) for kind in FIRST]
    row = {"log-normal keys": len(some)}
    for lookups, apart in LOOKUPS.items():
        tree = min(nanoseconds(in_tree, tree, some, 2, apart) for tree in trees)
        model = min(
            models, key=lambda model: nanoseconds(in_learned, model, some, 1, apart, times=1)
        )
        row |= {
            f"B-tree, ns, {lookups}": tree,
            f"learned, ns, {lookups}": nanoseconds(in_learned, model, some, 2, apart),
        }
        row[f"times as fast, {lookups}"] = tree / row[f"learned, ns, {lookups}"]
    rows.append(row)
growth = pd.DataFrame(rows)
growth.round({column: 2 if "times" in column else 0 for column in growth.columns})
