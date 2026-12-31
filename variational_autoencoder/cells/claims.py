# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def leads(rows, after):
    """For each number of latent variables, how far the paper's way is ahead on new pictures: the
    least it ever was once `after` million were seen, and at the end."""
    lead = rows.pivot(index="millions", columns=["latent", "way"], values="new")
    lead = lead.xs("the paper's way", axis=1, level="way") - lead.xs(
        "wake and sleep", axis=1, level="way"
    )
    out = pd.DataFrame({"least": lead[lead.index > after].min(), "last": lead.iloc[-1]})
    return out.sort_index()


def listed(values, digits=1):
    return ", ".join(f"{v:.{digits}f}" for v in values)


lead = leads(bounds, after=1)
end = bounds[bounds["millions"] == bounds["millions"].max()]
end = end[end["way"] == "the paper's way"].set_index("latent")
gap = end["learned from"] - end["new"]
drawn = draws.groupby(["millions", "draws"])["new"].mean().unstack()
behind = (drawn[10] - drawn[1])[drawn.index > drawn.index.max() / 2]
usual = noise["the usual way"] / noise["KL by hand"]
by_hand = noise["all drawn"] / noise["KL by hand"]
final = marginal[(marginal["millions"] == marginal["millions"].max()) & (marginal["of"] == "new")]
final = final.pivot(index="digits", columns="way", values="log p(x)")
ahead = final.sub(final["the paper's way"], axis=0).mul(-1)

claims = pd.DataFrame(
    [
        (
            "It ends at a better bound than wake and sleep, for every number of latent variables",
            f"ahead by {listed(lead['last'])} with 3, 5, 10, 20 and 200",
            word(lead["last"] >= 1),
        ),
        (
            "It gets there faster",
            f"never less than {lead['least'].min():.1f} ahead after the first million digits",
            word(lead["least"] > 0),
        ),
        (
            "More latent variables than needed do not overfit",
            f"new digits: {end['new'][20]:.1f} with 20, {end['new'][200]:.1f} with 200; ahead on "
            f"the ones learned from by {gap[20]:.1f} and {gap[200]:.1f}",
            word([end["new"][200] >= end["new"][20] - 1, gap[200] <= gap[20] + 1]),
        ),
        (
            "One draw for each digit is enough in batches of 100",
            f"behind ten draws by {listed(behind)} over the second half, from two starts",
            word(behind <= 1),
        ),
        (
            "The usual slope is far too noisy",
            f"{usual.min():,.0f} to {usual.max():,.0f} times the variance",
            word(usual >= 10),
        ),
        (
            "Working out the KL part by hand gives less noise",
            f"drawing it gives {listed(by_hand, 2)} times the variance",
            word(by_hand > 1),
        ),
        (
            "New digits are more likely than after wake and sleep",
            f"by {listed(ahead['wake and sleep'])} with 1,000 and 50,000 to learn from",
            word(ahead["wake and sleep"] > 0),
        ),
        (
            "Monte Carlo EM cannot keep up when there is a lot to learn from",
            f"behind by {listed(ahead['Monte Carlo EM'])} with 1,000 and 50,000",
            word([ahead["Monte Carlo EM"][50000] > 0]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
