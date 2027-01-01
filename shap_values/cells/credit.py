# @name Four ways to share out the credit
from math import factorial
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoLarsIC

# In all of these a *game* takes rows of 0s and 1s, one column for each feature, and says what the
# model answers when only the features with a 1 are known.


def exactly(game, count):
    """Shapley's values: what each feature adds, averaged over every order of adding them. It asks
    the game about every set of features, so it is for a few only."""
    sets = (np.arange(2**count)[:, None] >> np.arange(count)) & 1
    worth, sizes = game(sets), sets.sum(axis=1)
    share = np.array(
        [factorial(s) * factorial(count - s - 1) / factorial(count) for s in range(count)]
    )
    values = np.empty(count)
    for feature in range(count):
        without = np.flatnonzero(sets[:, feature] == 0)
        gains = worth[without + 2**feature] - worth[without]
        values[feature] = (share[sizes[without]] * gains).sum()
    return values


def by_sampling(game, count, runs, draw):
    """Shapley sampling: for each feature in turn, add it in random orders and average what it
    adds. Each try runs the model twice."""
    tries = max(1, runs // (2 * count))
    place = draw.random((tries, count, count)).argsort(axis=2).argsort(axis=2)
    own = np.arange(count)
    before = place < place[:, own, own][:, :, None]
    after = before.copy()
    after[:, own, own] = True
    worth = game(np.concatenate([after, before]).reshape(-1, count).astype(int))
    worth = worth.reshape(2, tries, count)
    return (worth[0] - worth[1]).mean(axis=0)


def kernel_sets(count, runs, draw):
    """Sets to ask about, drawn as often as the paper's kernel weighs them: the smallest and the
    largest sets most. Each set comes with its opposite."""
    sizes = np.arange(1, count)
    weight = (count - 1) / (sizes * (count - sizes))
    drawn = draw.choice(sizes, runs // 2, p=weight / weight.sum())
    sets = (draw.random((runs // 2, count)).argsort(axis=1).argsort(axis=1) < drawn[:, None]) * 1
    return np.concatenate([sets, 1 - sets])


def fit_line(sets, worth, none, full):
    """Least squares, with the values made to add up to what the whole answer differs from none."""
    last = sets[:, -1:]
    left = sets[:, :-1] - last
    right = worth - none - last[:, 0] * (full - none)
    values = np.linalg.lstsq(left, right, rcond=None)[0]
    return np.append(values, full - none - values.sum())


def kernel_shap(game, count, runs, draw, few=False):
    """Kernel SHAP. With `few`, a lasso first picks the features that matter, as in the paper, and
    the line is then fitted to those alone."""
    sets = kernel_sets(count, runs - 2, draw)
    none, full = game(np.array([[0] * count, [1] * count]))
    worth = game(sets)
    if not few:
        return fit_line(sets, worth, none, full)
    picked = np.flatnonzero(LassoLarsIC("bic", max_iter=30).fit(sets, worth).coef_)
    values = np.zeros(count)
    if len(picked):
        values[picked] = fit_line(sets[:, picked], worth, none, full)
    return values


def lime(game, count, runs, draw, few=False):
    """LIME as its authors' code does it for pictures: each feature is known or not by a coin toss,
    sets that point the same way as the full one weigh more, and a ridge keeps the values small.
    These settings also give the LIME bars of the paper's figure 4. With `few`, it first picks
    features by the same lasso as `kernel_shap`."""
    sets = draw.integers(0, 2, (runs, count))
    sets[0] = 1
    away = 1 - np.sqrt(sets.sum(axis=1) / count)
    weight = np.sqrt(np.exp(-(away**2) / 0.25**2))
    worth = game(sets)
    middle = np.average(sets, axis=0, weights=weight), np.average(worth, weights=weight)
    left = (sets - middle[0]) * np.sqrt(weight)[:, None]
    right = (worth - middle[1]) * np.sqrt(weight)
    picked = np.arange(count)
    if few:
        picked = np.flatnonzero(LassoLarsIC("bic", max_iter=30).fit(left, right).coef_)
    left, values = left[:, picked], np.zeros(count)
    values[picked] = np.linalg.solve(left.T @ left + np.eye(len(picked)), left.T @ right)
    return values


def all_to_the_largest(given):
    """How the first DeepLIFT goes back through a maximum of numbers that could have been 0."""
    return np.where(np.arange(len(given)) == np.argmax(given), np.max(given), 0)


def fever_and_cough(sets):
    """The paper's first story. The third symptom, congestion, never counts."""
    both = sets[:, 0] + sets[:, 1]
    return np.array([0.0, 5.0, 2.0])[both]


RIGHT = np.array([5.0, 4.0, 0.0])


def most_right(sets):
    """The second: three men share what the best of them earned for his right answers."""
    return (sets * RIGHT).max(axis=1)


draw = np.random.default_rng(0)
stories = pd.DataFrame(
    [
        {"story": story, "who says": who, **dict(zip("123", values, strict=True))}
        for story, game, people in (
            ("fever and cough, score 2", fever_and_cough, (1, 1, 0)),
            ("three men, 5 dollars", most_right, (3, 2, 0)),
        )
        for who, values in (
            ("people, most often (the paper's figure 4)", people),
            ("Shapley's values, exactly", exactly(game, 3)),
            ("Kernel SHAP", kernel_shap(game, 3, 1000, draw)),
            ("LIME", lime(game, 3, 5000, draw)),
        )
    ]
    + [
        {"story": "three men, 5 dollars", "who says": "first DeepLIFT"}
        | dict(zip("123", all_to_the_largest(RIGHT), strict=True))
    ]
)
stories.round(2)
