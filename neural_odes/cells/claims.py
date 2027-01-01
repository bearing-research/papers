# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


wrong = read_table.groupby("network")["wrong, %"].mean()
weights = read_table.groupby("network")["weights"].first()
by_adjoint, through_steps = (
    kept.loc[kept["way back"] == way, "MB"] for way in ("adjoint", "through the steps")
)
by_looks = by_tolerance.groupby("tolerance").mean().sort_index(ascending=False)
ratio = (by_tolerance["looks back"] / by_tolerance["looks there"]).median()
tied = np.corrcoef(by_tolerance["looks there"], by_tolerance["ms"])[0, 1]
grew = [(looks[1], looks[-1]) for (how, _), (_, looks) in readers.items() if how == "flow"]
misses = fits.pivot_table(index=["shape", "size"], columns="way", values="off by")
nearer = (misses["continuous"] < misses["planar layers"]).sum()
surprise = likely_table.pivot_table(index="points", columns="way", values="unlikely")
foretold_wrong, where_met = (
    foretold.pivot_table(index="which", columns="points seen", values=one)
    for one in ("off by", "where met")
)
claims = pd.DataFrame(
    [
        (
            "A network that flows reads digits as well as a residual network, with a third of the "
            "weights",
            f"{wrong['flow']:.2f}% wrong with {weights['flow']:,} weights, and "
            f"{wrong['residual']:.2f}% with {weights['residual']:,}",
            word(
                [
                    wrong["flow"] <= wrong["residual"] + 0.1,
                    weights["flow"] <= 0.4 * weights["residual"],
                ]
            ),
        ),
        (
            "The memory it needs to learn does not grow with its depth",
            f"{by_adjoint.min():.0f} to {by_adjoint.max():.0f} MB by the adjoint; going back through "
            f"2 to 32 steps takes {through_steps.iloc[0]:.0f} to {through_steps.iloc[-1]:.0f}",
            word(
                [
                    by_adjoint.max() < 1.1 * by_adjoint.min(),
                    through_steps.iloc[-1] >= 2 * max(through_steps.iloc[0], by_adjoint.max()),
                ]
            ),
        ),
        (
            "The tolerance trades error for time, which goes with the number of looks",
            f"off by {by_looks['off by'].iloc[0]:.0e} with {by_looks['looks there'].iloc[0]:.0f} "
            f"looks, and by {by_looks['off by'].iloc[-1]:.0e} with "
            f"{by_looks['looks there'].iloc[-1]:.0f}; time and looks go together ({tied:.3f})",
            word([(by_looks["off by"].diff().dropna() < 0).all(), tied > 0.95]),
        ),
        (
            "The way back takes about 0.8 times as many looks as the way there",
            f"{ratio:.2f} times as many, in the middle; 0.6 to below 1 counts",
            word([0.6 <= ratio < 1]),
        ),
        (
            "The network asks for more looks as it learns",
            ", ".join(f"{a} to {b}" for a, b in grew) + " looks from a tenth of the way to the end",
            word(b > a for a, b in grew),
        ),
        (
            "A continuous flow matches shapes better than as many planar layers",
            f"nearer in {nearer} of {len(misses)} cases; 8 to hold, 5 to hold in part",
            word([nearer >= 8, nearer >= 5]),
        ),
        (
            "It learns circles and moons by likelihood, and better than 64 planar layers",
            "; ".join(
                f"{name} {row['continuous']:.2f}, planar {row['planar layers']:.2f}"
                for name, row in surprise.iterrows()
            )
            + " (lower is better)",
            word(surprise["continuous"] < surprise["planar layers"] - 0.01),
        ),
        (
            "A flow foretells spirals better than a recurrent network",
            "at places met in learning, "
            + "; at all places, ".join(
                ", ".join(
                    f"{seen} points: off by {one.loc['latent ODE', seen]:.2f} and "
                    f"{one.loc['recurrent network', seen]:.2f}"
                    for seen in one
                )
                for one in (where_met, foretold_wrong)
            ),
            word(
                one.loc["latent ODE", seen] < one.loc["recurrent network", seen]
                for one in (where_met, foretold_wrong)
                for seen in one
            ),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
