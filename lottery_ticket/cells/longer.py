# @name As long as the paper trains
# @timeout 3600
PAPER_STEPS = 50_000


def one_longer(ticket, parts):
    keep = as_places(ticket["keep"])
    seed = [ticket["trial"], ticket["round"], 9]
    seen, _ = train(first_weights(ticket["trial"]), keep, parts, PAPER_STEPS, seed=seed)
    return {"trial": ticket["trial"], "round": ticket["round"], **seen}


parts = ready(pictures["digits"])
longer = side_by_side(
    one_longer,
    [(done, parts) for done in on_digits if done["round"] in (0, 7, 9)],
)
long_table = pd.DataFrame(longer).groupby("round")[NUMBERS].mean()
long_table.insert(0, "left, %", by_size.loc["winning ticket", "left, %"])
long_table.round(2).reset_index(drop=True)
