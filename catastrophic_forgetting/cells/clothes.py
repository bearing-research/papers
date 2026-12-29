# @name After ten tasks: which are left?
def left(pictures, method, learned=10):
    """% right on each task, once this many are learned, at the better of the rates tried."""
    rate = growth.sort_index().loc[(pictures, method)]["10 tasks"].idxmax()
    wanted = (ten["pictures"] == pictures) & (ten["method"] == method) & (ten["rate"] == rate)
    return ten[wanted & (ten["learned"] == learned)].set_index("task")["right"]


left_over = {}
for pictures, method in (
    ("digits", "EWC"),
    ("digits", "same memory stored"),
    ("clothes", "EWC"),
    ("clothes", "same memory stored"),
):
    left_over[f"{pictures}, {method}"] = left(pictures, method)
pd.DataFrame(left_over).round(1).reset_index()
