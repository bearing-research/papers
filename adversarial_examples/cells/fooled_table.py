# @name The attack on two models
import pandas as pd

test_x, test_y = ink(pictures["digits"]["test"][0]), pictures["digits"]["test"][1]


def before_and_after(network, x, y, eps):
    clean, _ = fooled(network, x, y)
    error, sure = fooled(network, fast_sign(network, x, y, eps), y)
    return {"wrong, %": clean, "wrong when attacked, %": error, "sure of the wrong answer, %": sure}


def average(rows, by):
    return pd.DataFrame(rows).groupby(by, sort=False).mean(numeric_only=True)


attacked = average(
    [
        {"model": name, **before_and_after(network, test_x, test_y, EPS)}
        for name, kind in (("softmax", networks["softmax"]), ("maxout", maxouts))
        for network in kind
    ],
    "model",
)


def rounded_sign(network, x, y):
    """The same attack with the slope as it is often written, the right answer's probability less
    1, in single precision."""
    score, seen = scores(network, x)
    back = chances(score)
    back[np.arange(len(y)), y] -= 1
    return x + np.float32(EPS) * np.sign(slopes(network, seen, back)[1])


by_rounding = {
    "maxout": np.mean([fooled(n, rounded_sign(n, test_x, test_y), test_y)[0] for n in maxouts]),
    "softmax": np.mean(
        [fooled(n, rounded_sign(n, test_x, test_y), test_y)[0] for n in networks["softmax"]]
    ),
}
attacked["with the slope rounded, %"] = attacked.index.map(by_rounding)
attacked.round(2).reset_index()
