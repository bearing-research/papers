# @name Round by round
import pandas as pd

NUMBERS = ["best step", "test at best", "test at end", "train at end"]
PLAIN = ["trial", "round", "left, %", *NUMBERS, "check right"]

tickets = pd.DataFrame(
    [{"pictures": done["pictures"], **{key: done[key] for key in PLAIN}} for done in rounds]
)
by_round = tickets.groupby(["pictures", "round"], sort=False)[["left, %", *NUMBERS]].mean()
by_round.loc["digits"].reset_index(drop=True).round(2)
