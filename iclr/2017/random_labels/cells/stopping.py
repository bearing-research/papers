# @name Stop early, or go on to the end
def at_best(share):
    """% right on new photos at the end, and at the best pass on the way there."""
    wanted = (networks["network"] == SMALL) & (networks["pictures"] == "photos")
    run = networks[wanted & (networks["wrong"] == share) & (networks["decay"] == 0)]
    top = run.loc[run["test"].idxmax()]
    return share, run["test"].iloc[-1], top["test"], top["pass"], top["train"]


stopping = pd.DataFrame(
    [at_best(share) for share in (0, 0.2, 0.4, 0.6, 0.8)],
    columns=["labels made random", "at the end", "at best", "best pass", "training right by then"],
)
stopping.round(1)
