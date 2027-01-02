# @name All the shoppers
# Score and success in the paper: figure 4.
PAPER = {
    "simple rule": (45.6, 9.6),
    "trained, types the instruction": (56.0, 26.3),
    "trained": (59.9, 29.1),
    "trained, then rewarded": (62.4, 28.7),
}
shoppers = pd.DataFrame(
    {
        "simple rule": summary(by_rule["all"]),
        "trained, types the instruction": summary(plainly),
        "trained": summary(taught),
        "trained, then rewarded": summary(rewarded),
        "few lines of code": summary(by_words["all"]),
    }
).T
paper = pd.DataFrame(PAPER, index=["score, paper", "right, paper"]).T
pd.concat([paper, shoppers.round(1)], axis=1).loc[shoppers.index]
