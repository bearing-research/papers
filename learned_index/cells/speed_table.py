# @name The fastest of each
def compared(name, lookups):
    tree, model = [fastest(name, sort, lookups) for sort in ("B-tree", "learned")]
    table = fastest(name, "plain table", lookups, at_most=model["MB"])
    some = speeds[(speeds["keys"] == name) & (speeds["lookups"] == lookups)]
    # A smaller B-tree that is as good as the fastest counts as well.
    close = some[(some["index"] == "B-tree") & (some["ns"] <= 1.05 * tree["ns"])]["MB"].min()
    small = some[(some["index"] == "learned") & (some["ns"] <= tree["ns"])]["MB"].min()
    timed = rounds[name, lookups]
    gains = timed["B-tree", tree["which"]] / timed["learned", model["which"]]
    return {
        "lookups": lookups,
        "keys": name,
        "B-tree, ns": tree["ns"],
        "learned, ns": model["ns"],
        "plain table no larger, ns": table["ns"],
        "learned over B-tree": tree["ns"] / model["ns"],
        "... in the worst round": gains.min(),
        "... in the best": gains.max(),
        "learned over plain table": table["ns"] / model["ns"],
        "B-tree within 5%, MB": close,
        "smallest learned as fast as the B-tree, MB": small,
        "times as small": close / small,
        "fastest learned": model["which"],
    }


best = pd.DataFrame([compared(name, lookups) for lookups in LOOKUPS for name in keys])
digits = {
    column: 0 if "ns" in column else 3 if "MB" in column else 1 if "small" in column else 2
    for column in best.columns
}
best.round(digits)
