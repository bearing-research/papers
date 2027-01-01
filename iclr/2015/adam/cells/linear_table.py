# @name Each method at its best step size
PAPER_FIGURE_1 = {  # its figure 1 at the end, read off the drawing
    ("digits", "AdaGrad"): 0.46,
    ("digits", "SGD"): 0.265,
    ("digits", "Adam"): 0.255,
    ("reviews", "AdaGrad"): 0.245,
    ("reviews", "RMSProp"): 0.26,
    ("reviews", "SGD"): 0.35,
    ("reviews", "Adam"): 0.24,
}


def family(method):
    """SGD counts once: its momentum is searched too, as the paper did."""
    return method.split(",")[0]


ends = linear[linear["pass"] == linear.groupby("task")["pass"].transform("max")].copy()
ends["who"] = ends["method"].map(family)
lowest = ends.loc[ends.groupby(["task", "shrinking steps", "who"])["cost"].idxmin()]
linear_table = lowest[
    ["task", "shrinking steps", "who", "method", "size", "cost", "wrong on new, %"]
].reset_index(drop=True)
linear_table["the paper, cost"] = [
    PAPER_FIGURE_1.get(key) for key in zip(linear_table["task"], linear_table["who"], strict=True)
]
linear_table.round(4)
