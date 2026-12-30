# @name The more keys, the more it helps?
# @timeout 3600
rows = []
for every in (50, 10, 5, 1):
    some = keys["log-normal"][::every].copy()
    finders = {("B-tree", page): (in_tree, b_tree(some, page)) for page in PAGES} | {
        ("learned", kind): (in_learned, learned(some, kind, firsts["log-normal", kind], 1_000))
        for kind in FIRST
    }
    row = {"log-normal keys": len(some)}
    for lookups, apart in LOOKUPS.items():
        # Pick on some lookups, and time on others.
        tried = side_by_side(finders, some, 1, apart, rounds=3).median()
        pair = {
            sort: min((one for one in finders if one[0] == sort), key=tried.get)
            for sort in ("B-tree", "learned")
        }
        timed = side_by_side({one: finders[one] for one in pair.values()}, some, 2, apart).median()
        for sort, one in pair.items():
            row[f"{sort}, ns, {lookups}"] = timed[one]
        row[f"times as fast, {lookups}"] = timed[pair["B-tree"]] / timed[pair["learned"]]
    rows.append(row)
growth = pd.DataFrame(rows)
growth.round({column: 2 if "times" in column else 0 for column in growth.columns})
