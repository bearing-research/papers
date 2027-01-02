# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


EVEN, FADED, SLOWEST = FADING
ends = curve_runs.groupby("the network sees").mean()
leftover = ends["left of the fastest third"]


def theory_near(name):
    """Over the run of each curve: the middle ratio of the error seen to the one foretold,
    whichever way is larger, how well their logs go together, and the ratio at the end."""
    ratios, together, last = [], [], []
    for number in range(4):
        run = learned_curves[name, number]
        seen, theory = run["shown"][1:], run["shown, foretold"][1:]
        ratios.append(np.median(np.maximum(seen / theory, theory / seen)))
        together.append(np.corrcoef(np.log(seen), np.log(theory))[0, 1])
        last.append(max(seen[-1] / theory[-1], theory[-1] / seen[-1]))
    return tuple(float(np.mean(some)) for some in (ratios, together, last))


nearness = {name: theory_near(name) for name in [*FADING, "no waves"]}
by_scale = spread_runs.groupby(["kind", "drawn", "scale"], dropna=False)[["error", "spread"]].mean()
best_drawn = {}
for kind in KINDS:
    for shape in SHAPES:
        some = by_scale.loc[kind, shape]
        best_drawn[kind, shape] = some.loc[some["error"].idxmin()]
best_errors = {k: [best_drawn[k, s]["error"] for s in SHAPES] for k in KINDS}
best_spreads = {k: [best_drawn[k, s]["spread"] for s in SHAPES] for k in KINDS}
all_waves = {k: by_scale.loc[k, "all of them"]["error"].iloc[0] for k in KINDS}
by_curve = {
    (kind, number): some.dropna().set_index(["drawn", "scale"])["error"]
    for (kind, number), some in spread_runs.groupby(["kind", "curve"])
}


def sixteen(kind):
    """The error with 16 waves, their shape and scale chosen on the other curve of the kind."""
    return np.mean([by_curve[kind, n][by_curve[kind, 1 - n].idxmin()] for n in range(CURVES)])


few_waves = {k: sixteen(k) / all_waves[k] for k in KINDS}
worst_spread = {
    k: min(by_scale.loc[k, s]["error"].max() / best_drawn[k, s]["error"] for s in SHAPES)
    for k in KINDS
}
HOWS = ("the place itself", "one wave a side", "waves along the sides", "bell-shaped waves")
painted_means = painted_runs.groupby(["pictures", "the network sees"])["score"].mean()
scan_means = scan_runs.groupby("the network sees")["score"].mean()


def ahead(runs, number):
    """On how many pictures the bell-shaped waves beat those along the sides, and of how many."""
    wide = runs.pivot(index=number, columns="the network sees", values="score")
    return int((wide[HOWS[3]] > wide[HOWS[2]]).sum()), len(wide)


def in_order(scores, wins):
    """Whether no waves, one wave, and many waves come in this order, and the bell-shaped ones
    come last, on average and on all pictures but one at most."""
    plain, one, along, bell = scores
    return [plain < one < min(along, bell), bell > along and wins[0] >= wins[1] - 1]


painted = {kind: [painted_means[kind, how] for how in HOWS] for kind in all_pictures}
scan_scores = [scan_means[how] for how in HOWS]
wins = {
    **{k: ahead(painted_runs[painted_runs["pictures"] == k], "number") for k in all_pictures},
    "heads": ahead(scan_runs, "head"),
}


def written(scores):
    return ", ".join(f"{score:.1f}" for score in scores)


claims = pd.DataFrame(
    [
        (
            "A plain network cannot learn the fast parts of a curve; with waves it can",
            "error left in the fastest third, next to the plain network's, where a tenth is asked for: "
            f"{leftover[FADED] / leftover['no waves']:.2f} with less of the faster waves; not "
            f"counted, {leftover[EVEN] / leftover['no waves']:.4f} with all alike",
            word([leftover[FADED] <= 0.1 * leftover["no waves"]]),
        ),
        (
            "The weights of the waves tune it: too few fast ones underfit, too many overfit",
            "error between the points shown, and on them: "
            + "; ".join(
                f"{name} {ends.loc[name, 'error between them']:.4f} and "
                f"{ends.loc[name, 'error on the points shown']:.1e}"
                for name in FADING
            ),
            word(
                [
                    ends.loc[list(FADING), "error between them"].idxmin() == FADED,
                    ends.loc[list(FADING), "error on the points shown"].idxmin() == EVEN,
                ]
            ),
        ),
        (
            "The theory of wide networks foretells how they learn",
            "middle ratio of the errors, how well their logs go together, and the ratio at the end: "
            + "; ".join(
                f"{name} {r:.2f}, {c:.3f}, {e:.2f}" for name, (r, c, e) in nearness.items()
            ),
            word(r <= 2 and c > 0.95 for r, c, _ in nearness.values()),
        ),
        (
            "How widely the waves spread matters, not the shape they are drawn from",
            "best of the four shapes, largest next to smallest, for each kind of curve: errors "
            + ", ".join(f"{max(e) / min(e):.2f}" for e in best_errors.values())
            + "; spreads "
            + ", ".join(f"{max(s) / min(s):.2f}" for s in best_spreads.values())
            + "; worst spread next to the best, errors "
            + ", ".join(f"{w:.1f}" for w in worst_spread.values()),
            word(
                worst_spread[k] >= 1.5
                and max(best_errors[k]) <= 1.5 * min(best_errors[k])
                and max(best_spreads[k]) <= 2 * min(best_spreads[k])
                for k in KINDS
            ),
        ),
        (
            "Sixteen waves drawn by chance do as well as all of them",
            "shape and spread chosen on the other curve, error next to that with all 512: "
            + ", ".join(f"{few:.2f}" for few in few_waves.values()),
            word(few <= 1.5 for few in few_waves.values()),
        ),
        (
            "On pictures, any waves beat none, and those drawn by chance are best",
            "none, one a side, along the sides, bell-shaped: "
            + "; ".join(f"{kind} {written(scores)}" for kind, scores in painted.items())
            + "; the last ahead on "
            + ", ".join(f"{wins[k][0]} of {wins[k][1]} ({k})" for k in painted),
            word(mark for kind in painted for mark in in_order(painted[kind], wins[kind])),
        ),
        (
            "The same for a scan from a few sides",
            f"made-up heads: {written(scan_scores)}; the last ahead on {wins['heads'][0]} of "
            f"{wins['heads'][1]}",
            word(in_order(scan_scores, wins["heads"])),
        ),
        (
            "The same for solid shapes, resonance scans and views of a scene",
            "too much computing for here",
            "not tested",
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
