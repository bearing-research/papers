# @name The network at the end
# Its figure 2a, read off the drawing: training cost after 50 passes, and after all 200.
PAPER_FIGURE_2 = {
    "Adam": (0.0218, 0.0065),
    "SGD": (0.0302, 0.0104),
    "AdaDelta": (0.0383, 0.0129),
    "RMSProp": (0.0263, 0.0150),
    "AdaGrad": (0.0336, 0.0168),
}
deep_runs = network.assign(who=network["method"].map(family))
finished = deep_runs[deep_runs["pass"] == LONG]
network_table = finished.loc[finished.groupby("who")["cost"].idxmin()].sort_values("cost")
network_table = network_table.set_index("who")[["size", "cost", "wrong on new, %"]]
for place, at in enumerate((50, 200)):
    network_table[f"the paper, after {at}"] = {k: v[place] for k, v in PAPER_FIGURE_2.items()}
network_table.reset_index().round(4)
