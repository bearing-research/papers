# @name Each network at four sizes
runs = pd.concat(
    [
        tickets[tickets["pictures"] == "digits"].assign(network="winning ticket"),
        pd.DataFrame([{key: done[key] for key in ["network", *PLAIN]} for done in others]),
    ],
    ignore_index=True,
).drop(columns="pictures")
by_size = runs.groupby(["network", "round"], sort=False)[["left, %", *NUMBERS]].mean()


rows = []
for kind, at in by_size.groupby(level="network", sort=False):
    at = at.droplevel("network").loc[LOOKED_AT]
    sizes = [f"{left:.1f}%" for left in at["left, %"]]
    rows.append(
        {"network": kind}
        | {f"best step at {s}": int(step) for s, step in zip(sizes, at["best step"], strict=True)}
        | {f"right at {s}": round(y, 2) for s, y in zip(sizes, at["test at best"], strict=True)}
    )
pd.DataFrame(rows)
