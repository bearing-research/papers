# @name A loss with a corner in it
from sklearn.svm import LinearSVC


def machine(keep):
    """A linear support vector machine: the paper's loss, 0.005 |w|^2 and the mean hinge."""
    learner = LinearSVC(
        loss="hinge", C=1 / (DECAY * len(pair_y)), fit_intercept=False, tol=1e-8, max_iter=10**6
    )
    return learner.fit(pair_x[keep], pair_y[keep]).coef_[0]


def hinge(weights, a, b):
    return max(0, 1 - b * (a @ weights))


def said_with(smooth, weights, a, b):
    """What the formula says when the corner of the hinge is rounded this much."""
    away = 1 - pair_y * (pair_x @ weights)
    if smooth:
        steep = expit(away / smooth)
        much, own = steep * (1 - steep) / smooth, expit((1 - b * (a @ weights)) / smooth)
    else:
        steep, much, own = away > 0, np.zeros(len(pair_y)), 1
    hessian = (pair_x * much[:, None]).T @ pair_x / len(pair_y) + DECAY * np.eye(len(a))
    return b * pair_y * own * steep * (pair_x @ np.linalg.solve(hessian, a)) / len(pair_y)


everyone = np.arange(len(pair_y))
svm = machine(everyone)
SMOOTH = (0, 0.001, 0.01, 0.1)
hinged = []
for new in np.flatnonzero(pair_new_y * (pair_new_x @ svm) < 0)[:5]:
    a, b = pair_new_x[new], pair_new_y[new]
    said = {smooth: said_with(smooth, svm, a, b) for smooth in SMOOTH}
    most = np.argsort(-abs(said[0.001]))[:100]
    actual = [hinge(machine(np.delete(everyone, n)), a, b) - hinge(svm, a, b) for n in most]
    for smooth in SMOOTH:
        hinged += [
            {"new digit": new, "rounded by": smooth, "predicted": p, "actual": t}
            for p, t in zip(said[smooth][most], actual, strict=True)
        ]
hinged = pd.DataFrame(hinged)
hinged_r = pd.DataFrame(
    [
        {
            "rounded by": smooth,
            "r": np.mean(
                [
                    np.corrcoef(g["predicted"], g["actual"])[0, 1]
                    for _, g in some.groupby("new digit")
                ]
            ),
            "largest predicted": some["predicted"].abs().max(),
            "largest actual": some["actual"].abs().max(),
        }
        for smooth, some in hinged.groupby("rounded by")
    ]
)
hinged_r.round(3)
