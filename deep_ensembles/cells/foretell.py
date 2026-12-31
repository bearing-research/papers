# @name How surprised are they by new rows?
# @timeout 7200
def results(name):
    """Each way on 20 splits of the rows, 5 for the large protein table, as in the paper."""
    x, y, new_x, new_y, scale = splits(name, 5 if name == "protein" else 20)
    out = []
    for kind in KINDS:
        best, count = chosen[name, kind], 1 if kind == "dropout" else 5
        drops = (best["drop"],)
        nets = learn(name, kind, x, y, (best["rate"],), drops, count)
        said = surprises(nets, kind, new_x, new_y, scale, drops)
        surprised = said[0][:, 0, 0, best["noise"]] if kind == "dropout" else said[0][:, 0, 0]
        out.append((kind, surprised, said[1][:, 0, 0]))
        if kind == "log score":
            first = jax.tree.map(lambda w: w[:, :, :, :1], nets)
            alone = surprises(first, kind, new_x, new_y, scale)
            out.append(("one network", alone[0][:, 0, 0], alone[1][:, 0, 0]))
    return [
        {"table": name, "way": way, "split": n, "surprise": s, "miss": m}
        for way, surprised, missed in out
        for n, (s, m) in enumerate(zip(surprised, missed, strict=True))
    ]


runs = pd.DataFrame([row for name in TABLES for row in results(name)])
# Minus log likelihood in the paper's table 1: MC dropout, then deep ensembles.
PAPER = {
    "concrete": (3.04, 3.06),
    "energy": (1.99, 1.38),
    "robot arm": (-0.95, -1.20),
    "ship": (-3.80, -5.63),
    "power plant": (2.80, 2.79),
    "protein": (2.89, 2.83),
    "red wine": (0.93, 0.94),
    "yacht": (1.55, 1.18),
}
surprised = runs.pivot_table(index="table", columns="way", values="surprise", sort=False)
missed = runs.pivot_table(index="table", columns="way", values="miss", sort=False)
paper = pd.DataFrame(PAPER, index=["dropout, paper", "five networks, paper"]).T
shown = surprised.rename(columns={"log score": "five networks", "squares": "five, on squares"})
pd.concat([shown, paper], axis=1).loc[list(TABLES)].rename_axis("table").reset_index().round(2)
