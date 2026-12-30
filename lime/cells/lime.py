# @name Explain a prediction, four ways
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse
from sklearn.linear_model import lars_path
from threadpoolctl import threadpool_limits


# A model here is a function: a sparse 0/1 matrix, a row for each text and a column for each
# word, to the chance of the class "good". A text is an array of the words it has.
def without(words, count, kept):
    """Texts with only some of the words of one: a 0/1 matrix `kept`, a column for each word."""
    ends = np.concatenate([[0], np.count_nonzero(kept, axis=1).cumsum()])
    columns = words[np.flatnonzero(kept) % len(words)]
    ones = np.ones(len(columns), np.float32)
    return sparse.csr_matrix((ones, columns, ends), shape=(len(kept), count))


def ask_around(model, words, count, samples=15_000, rng=None):
    """Leave out words of a text at random, any number of them, and ask the model each time."""
    rng = rng or np.random.default_rng(0)
    d = len(words)
    left = rng.integers(1, max(d, 2), samples)
    left[0] = d  # the text itself comes first
    draws = rng.random((samples, d))
    last = np.take_along_axis(np.sort(draws, axis=1), left[:, None] - 1, axis=1)
    kept = (draws <= last).astype(np.float32)  # each row keeps `left` words, any with equal chance
    return words, kept, model(without(words, count, kept))


def fit_line(asked, k=10, width=0.25, fit_constant=False):
    """The k words that matter most near a text, the weight of each, and the constant they are
    added to. The authors' code takes the plain mean of the model's answers as that constant.
    `fit_constant` fits it with the weights instead."""
    words, kept, chance = asked
    far = 1 - np.sqrt(kept.mean(axis=1))  # the cosine distance to the whole text
    near = np.exp(-((far / width) ** 2) / 2)  # its square is the paper's kernel
    middle, usual = chance.mean(), np.zeros(len(words))
    if fit_constant:  # the same as a column of ones: take the weighted means out of both sides
        trust = near**2 / (near**2).sum()
        middle, usual = trust @ chance, trust @ kept
    x, y = (kept - usual) * near[:, None], (chance - middle) * near
    gram, xy = x.T @ x, x.T @ y
    # The path adds a word at a time. Twice k steps are enough to pass k words.
    _, _, path = lars_path(x, y, Gram=gram, Xy=xy, method="lasso", max_iter=2 * k)
    sizes = (path != 0).sum(axis=0)
    chosen = path[:, np.flatnonzero(sizes <= k)[-1]].nonzero()[0]
    weights = np.linalg.lstsq(gram[np.ix_(chosen, chosen)], xy[chosen], rcond=None)[0]
    first = np.argsort(-np.abs(weights))
    return words[chosen[first]], weights[first], middle - usual[chosen] @ weights


def lime(model, words, count, k=10, samples=15_000, rng=None, **how):
    """The paper's algorithm 1."""
    return fit_line(ask_around(model, words, count, samples, rng), k, **how)


def greedy(model, words, count, k=10, until_it_flips=False):
    """Take out the word that supports the predicted class most, again and again."""
    kept, out = np.ones(len(words), np.float32), []
    whole = model(without(words, count, kept[None]))[0]
    sign = 1 if whole > 0.5 else -1
    now = whole
    while len(out) < min(k, len(words)):
        there = np.flatnonzero(kept)
        tries = np.repeat(kept[None], len(there), axis=0)
        tries[np.arange(len(there)), there] = 0
        chances = model(without(words, count, tries))
        falls = sign * (now - chances)
        best = falls.argmax()
        if falls[best] < 0:
            break
        out.append(there[best])
        kept[there[best]] = 0
        now = chances[best]
        if until_it_flips and (now > 0.5) != (whole > 0.5):
            break
    return words[out]


def one_out(model, words, count, k=10):
    """Take out each word once. The k that move the prediction most, up or down, and by how much."""
    d = len(words)
    chance = model(without(words, count, np.vstack([np.ones(d), 1 - np.eye(d)])))
    moves = chance[0] - chance[1:]
    first = np.argsort(-np.abs(moves), kind="stable")[:k]
    return words[first], moves[first], chance[0]


class Parzen:
    """The rival that copies the whole model, by a weighted vote of the training texts."""

    def __init__(self, x, guesses, width):
        self.x, self.ones, self.width = x.toarray().astype(np.float32), guesses == 1, width
        self.size = self.x.sum(axis=1)

    def explain(self, words, count, k=10):
        """The k words with the steepest slope of that vote, the slopes, and the vote."""
        there = self.x[:, words]
        far = self.size - 2 * there.sum(axis=1)  # squared, less this text's own size
        votes = np.exp(-0.5 * (far - far.min()) / self.width**2)
        share = votes[self.ones].sum() / votes.sum()
        pull = np.where(self.ones, votes, 0) / votes.sum() - share * votes / votes.sum()
        slopes = pull @ (there - 1) / self.width**2
        first = np.argsort(-np.abs(slopes), kind="stable")[:k]
        return words[first], slopes[first], share


def side_by_side(do, jobs):
    """Do every job, as many at once as the machine has cores."""
    with threadpool_limits(1), ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(do, jobs))
