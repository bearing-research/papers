# @name Ten tasks, against the paper
def after(method, tasks, pictures="digits"):
    """% right over the tasks so far, at the better of the learning rates tried."""
    column = "1 task" if tasks == 1 else f"{tasks} tasks"
    return (
        growth.sort_index().loc[(pictures, method)].sort_values(growth.columns[-1])[column].iloc[-1]
    )


COUNTS = [n for n in (2, 4, 6, 8, 10) if n <= MANY]
ten_table = pd.DataFrame(
    {
        "tasks": COUNTS,
        "EWC, paper": [PAPER_TEN["EWC"][n] for n in COUNTS],
        "EWC, here": [after("EWC", n) for n in COUNTS],
        "dropout, paper": [PAPER_TEN["dropout"][n] for n in COUNTS],
        "dropout, here": [after("dropout", n) for n in COUNTS],
        "plain, here": [after("plain", n) for n in COUNTS],
    }
)
ten_table.round(1)
