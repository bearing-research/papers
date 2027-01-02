# @name More grids, and more forest
plt.style.use("strata")


def draw_forests(rows):
    grids = rows[rows["way"] == "grids"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    some = grids[grids["rows"] == grids["rows"].max()].sort_values("count")
    left.plot(some["count"], some["error"], marker="o")
    left.set_xlabel("number of grids")
    left.set_ylabel("new patches of forest told wrong, %")
    left.set_title("All 522,911 patches to learn from")
    some = grids[grids["count"] == 50].sort_values("rows")
    right.semilogx(some["rows"], some["error"], marker="o")
    right.set_xticks(some["rows"], [f"{rows / 1000:.0f}" for rows in some["rows"]])
    right.minorticks_off()
    right.set_xlabel("thousand patches to learn from")
    right.set_title("50 grids")
    left.set_ylim(0)
    return fig


draw_forests(forests)
