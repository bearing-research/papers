# @name The fastest of each
def compared(name, lookups):
    tree, model = [fastest(name, sort, lookups) for sort in ("B-tree", "learned")]
    table = fastest(name, "plain table", lookups, at_most=model["MB"])
    small = speeds[(speeds["keys"] == name) & (speeds["lookups"] == lookups)]
    small = small[(small["index"] == "learned") & (small["ns"] <= tree["ns"])]["MB"].min()
    return {
        "lookups": lookups,
        "keys": name,
        "B-tree, ns": tree["ns"],
        "learned, ns": model["ns"],
        "plain table no larger, ns": table["ns"],
        "learned over B-tree": tree["ns"] / model["ns"],
        "learned over plain table": table["ns"] / model["ns"],
        "B-tree, MB": tree["MB"],
        "learned, MB": model["MB"],
        "smallest learned as fast as the B-tree, MB": small,
        "times as small as the B-tree": tree["MB"] / small,
        "fastest learned": model["which"],
    }


best = pd.DataFrame([compared(name, lookups) for lookups in LOOKUPS for name in keys])
digits = {column: 0 if "ns" in column else 2 if "over" in column else 3 for column in best.columns}
best.round(digits)
