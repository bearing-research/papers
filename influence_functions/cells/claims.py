# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def span(values, digits=2):
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


exact_fit = fits(removed)
quick_fit = fits(removed, "quick, 10 repeats")
one_fit = fits(removed, "quick, 1 repeat")
shared_top = []
for _, some in removed.groupby("new digit"):
    top, quick_top = (
        set(abs(some[c]).nlargest(50).index) for c in ("predicted", "quick, 1 repeat")
    )
    shared_top.append(2 * len(top & quick_top))
net_fit = fits(net_removed[net_removed["more steps"] == 1000])
hinge_r = hinged_r.set_index("rounded by")["r"]
part_r = parts.pivot(index="new digit", columns="formula", values="r").mean()
at_ten = (
    repairs[np.isclose(repairs["checked, %"], 10)].groupby("way")[["found, %", "right, %"]].mean()
)
found_by, right_by = at_ten["found, %"], at_ten["right, %"]

claims = pd.DataFrame(
    [
        (
            "Softmax: the formula matches learning again without a picture (its figure 2)",
            f"correlation {span(exact_fit['r'], 4)}, slope {span(exact_fit['slope'])}",
            word([*(exact_fit["r"] >= 0.95), *exact_fit["slope"].between(0.8, 1.25)]),
        ),
        (
            "So does a quick guess, 10 repeats of 5,000 steps that see one picture each",
            f"correlation {span(quick_fit['r'], 3)}",
            word(quick_fit["r"] >= 0.95),
        ),
        (
            "One repeat is noisier, but still finds the pictures that matter most",
            f"correlation {span(one_fit['r'])}; {span(shared_top, 0)}% of the first 50 the same",
            word([min(shared_top) >= 50]),
        ),
        (
            "A convolutional network, not at its lowest point: correlation 0.86",
            f"{net_fit['r'].mean():.2f} on average, {span(net_fit['r'])}",
            word([net_fit["r"].mean() >= 0.75]),
        ),
        (
            "A loss with a corner: useless as it is, correlation 0.95 rounded by 0.001",
            f"{hinge_r[0]:.2f} as it is, "
            + ", ".join(f"{hinge_r[s]:.2f} by {s:g}" for s in (0.001, 0.01, 0.1)),
            word([hinge_r[0.001] >= 0.85 and hinge_r[0.001] > hinge_r[0]]),
        ),
        (
            "Without the loss or without the Hessian the formula misses what matters",
            ", ".join(f"{way} {r:.2f}" for way, r in part_r.sort_values(ascending=False).items()),
            word(part_r["all of it"] >= part_r.drop("all of it") + 0.05),
        ),
        (
            "Four children among 20,000 patients come first, 30 to 40 times ahead of the next",
            f"first for {children['the four come first, %']:.0f}% of the misled children, "
            f"{children['times the next']:.0f} times the next",
            word([children["the four come first, %"] >= 50 and children["times the next"] >= 10]),
        ),
        (
            "The model's weights do not show it: 14 of 127 are larger than the one for children",
            f"{children['larger weights']} of {told.shape[1]} are larger",
            word([children["larger weights"] >= 4]),
        ),
        (
            "Wrong labels: checking 10% of the mail finds 62% of them by influence, 51% by loss",
            f"{found_by['influence']:.0f}% and {found_by['loss']:.0f}%",
            word([found_by["influence"] >= found_by["loss"] + 5]),
        ),
        (
            "Putting those right tells more new mail right: 95.5 against 93.2%",
            f"{right_by['influence']:.1f} against {right_by['loss']:.1f}%",
            word([right_by["influence"] > right_by["loss"]]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
