# @name How straight the network is
ALONG = np.linspace(0, 0.5, 21)  # The attack's sizes looked at; 0.25 is the eleventh.


def straightness(path):
    """How well a straight line fits each of the ten scores, on average: 1 is perfectly."""
    off = path - path.mean(axis=0)
    at = np.linspace(-1, 1, len(path))[:, None, None]
    line = at * (off * at).sum(axis=0) / (at**2).sum()
    return float((1 - ((off - line) ** 2).sum(axis=0) / (off**2).sum(axis=0)).mean())


def line_test(network, x, y):
    score, seen = scores(network, x)
    _, slope = slopes(network, seen, push(score, y))
    way = np.sign(slope)
    path = np.stack([scores(network, x + np.float32(eps) * way)[0] for eps in ALONG])

    # Of the digits first right and wrong at 0.25, those wrong at every size from there to 0.5.
    wrong = path.argmax(axis=2) != y
    caught = ~wrong[0] & wrong[10]

    # Push the best wrong answer over the right one: how much of what a straight line foretells
    # comes true?
    rows = np.arange(len(y))
    others = score.copy()
    others[rows, y] = -np.inf
    rival = others.argmax(axis=1)
    back = np.zeros_like(score)
    back[rows, rival], back[rows, y] = 1, -1
    _, slope = slopes(network, seen, back)
    after = scores(network, x + np.float32(EPS) * np.sign(slope))[0]
    rise = (after[rows, rival] - after[rows, y]) - (score[rows, rival] - score[rows, y])
    return {
        "R squared of a line": straightness(path[:11]),
        "R squared of a line, 0.25 to 0.5": straightness(path[10:]),
        "still wrong up to 0.5, %": float(wrong[10:, caught].all(axis=0).mean() * 100),
        "rise, share of the foretold": float(np.median(rise / (EPS * np.abs(slope).sum(axis=1)))),
    }


straight = pd.DataFrame(side_by_side(line_test, [(n, test_x, test_y) for n in maxouts]))


def only(digits, x, y):
    """The pictures of these digits alone."""
    chosen = np.isin(y, digits)
    return x[chosen], y[chosen]


# Logistic regression on 3s and 7s: for a model that is a straight line, the attack is exact.
two = train([], *only((3, 7), *pictures["digits"]["train"]), seed=0)
two_x, two_y = only((3, 7), test_x, test_y)
two_clean, _ = fooled(two, two_x, two_y)
two_attacked, _ = fooled(two, fast_sign(two, two_x, two_y), two_y)
straight.mean().round(3).to_frame("average of five networks").rename_axis("measure").reset_index()
