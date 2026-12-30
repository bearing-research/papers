# LIME, rebuilt

Marco Tulio Ribeiro, Sameer Singh and Carlos Guestrin, KDD 2016
([paper](https://arxiv.org/abs/1602.04938)).

A model says that a review is a bad one. Why? *"Why Should I Trust You?": Explaining the
Predictions of Any Classifier* answers for one prediction at a time, and for any model, as it only
asks the model questions. It leaves out words at random, looks at how the answers change, and fits
a simple line to them. The words with the most weight in that line are the explanation. The
method, LIME, became one of the most used ways to explain a model.

This notebook writes LIME and its rivals in a few lines each, repeats the paper's tests on its
data, and then asks what the paper did not: whether simpler ways do as well, and how much better a
perfect explanation could do.

**What came out**

- LIME finds 91 to 92% of the words that a sparse regression used, as the paper says. For a
  decision tree it finds 86 to 88%, not 97%. In about one review of ten the tree gives the same
  answer whatever is left out, and LIME has no words to show. The authors' code then returns the
  whole review and counts it as found. Counted so, it is 97% here too.
- One small change finds all of a regression's words: let the line fit its own constant, as the
  authors' later package does. So does something simpler, taking out one word at a time. For a
  tree that finds only 58 to 68%.
- On reviews of kitchen things, which the paper does not report, one of its rivals finds more than
  LIME: Parzen has 98% of a regression's words and 92% of a tree's, LIME 87 and 82%.
- With LIME, a user can tell which predictions to trust: F1 of 94 to 97, as in the paper. But most
  predictions deserve trust, and a user who trusts all of them has 89 to 96.
- With ten explanations of each, a user of LIME picks the better of two models 66 to 74% of the
  time, and the paper has 65 to 72%. That is about as good as explanations can do here. A user
  who knows exactly which predictions hang on the misleading words is right 68 to 72% of the time.
  For a forest, adding up its own importances does a little better, 73 to 78%.
- Two runs of LIME do not give quite the same words. With 15,000 samples they share about 9 of 10,
  and 8 for the nearest-neighbor model on books. With 5,000 it is 7 to 9.
- A model that is right on 94% of newsgroup posts is right on 55% of web pages about the same two
  subjects, and the words LIME shows say why: *writes*, *In*, *article*, *Re*. Without headers and
  quotes the model shows better words, and is right on only 57% of the pages.

That LIME's words change from run to run, and depend on how it is set, has been studied by
[Alvarez-Melis and Jaakkola (2018)](https://arxiv.org/abs/1806.08049) and
[Garreau and von Luxburg (2020)](https://arxiv.org/abs/2001.03447), among others.

Press **Run All**. The first run downloads 108 MB. The rest takes about 30 minutes on four cores.

## Explaining one prediction

LIME leaves out words of a text at random, thousands of times, and asks the model each time. Then
it fits a line to the answers, in which texts closer to the whole one count more. The ten words
with a place in that line are the explanation.

The paper compares it with three others. *Parzen* copies the whole model by a vote of the training
texts, and takes the words with the steepest slope. *Greedy* takes out the word that supports the
prediction most, again and again. *Random* picks ten words. This notebook adds a fourth: take each
word out once, and keep the ten that move the prediction most, up or down.

## Explain a prediction, four ways

<sub>**kind** python</sub>

```python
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
```

## Reviews from Amazon

Each kind has 2,000 reviews, half good and half bad, as lists of the words in them. The paper uses
books and DVDs. Electronics and kitchen things come from the same collection, and the paper does
not report them.

## Read the reviews

<sub>**kind** python</sub>

```python
# @name Read the reviews
# @fetch books_good https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/books/positive.review
# @fetch books_bad https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/books/negative.review
# @fetch dvds_good https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/dvd/positive.review
# @fetch dvds_bad https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/dvd/negative.review
# @fetch electronics_good https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/electronics/positive.review
# @fetch electronics_bad https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/electronics/negative.review
# @fetch kitchen_good https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/kitchen/positive.review
# @fetch kitchen_bad https://huggingface.co/datasets/katossky/multi-domain-sentiment/resolve/b15129889c9667380958dad75185c1d22d46b262/kitchen/negative.review
import re

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


def words_of(line):
    """A line lists words and pairs of words with their counts. Keep the single words."""
    return " ".join(w for w in re.findall(r"(\w*?):\d", line) if "_" not in w)


def read_reviews(good, bad, seed=1):
    """1,600 reviews to learn from and 400 to test on, half of each good, as 0/1 matrices."""
    rng = np.random.default_rng(seed)
    texts = [[words_of(line) for line in f.read_text("utf-8").splitlines()] for f in (good, bad)]
    texts = [[t[i] for i in rng.permutation(len(t))] for t in texts]
    old = texts[0][:800] + texts[1][:800]
    new = texts[0][800:] + texts[1][800:]
    counter = CountVectorizer(lowercase=False, binary=True, dtype=np.float32)
    x, x_new = counter.fit_transform(old), counter.transform(new)
    return {
        "x": x,
        "y": np.repeat([1, 0], 800),
        "x_new": x_new,
        "y_new": np.repeat([1, 0], [len(texts[0]) - 800, len(texts[1]) - 800]),
        "words": counter.get_feature_names_out(),
    }


reviews = {
    "books": read_reviews(books_good, books_bad),
    "DVDs": read_reviews(dvds_good, dvds_bad),
    "electronics": read_reviews(electronics_good, electronics_bad),
    "kitchen": read_reviews(kitchen_good, kitchen_bad),
}
pd.DataFrame(
    [
        {
            "reviews of": name,
            "to learn from": d["x"].shape[0],
            "to test on": d["x_new"].shape[0],
            "different words": len(d["words"]),
            "words in a review": d["x_new"].sum(axis=1).mean(),
        }
        for name, d in reviews.items()
    ]
).round(0)
```

**Output**

| reviews of | to learn from | to test on | different words | words in a review |
| --- | --- | --- | --- | --- |
| books | 1600 | 400 | 19406 | 79 |
| DVDs | 1600 | 400 | 19284 | 75 |
| electronics | 1600 | 400 | 10085 | 51 |
| kitchen | 1600 | 400 | 8638 | 47 |

## Two models that show their reasons

<sub>**kind** python</sub>

```python
# @name Two models that show their reasons
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def sparse_regression(x, y, most=10):
    """Logistic regression that uses at most ten words of any training text."""
    for strength in np.arange(0.1, 0, -0.01):
        model = LogisticRegression(l1_ratio=1, alpha=1 / strength, solver="newton-cd").fit(x, y)
        used = model.coef_[0] != 0
        if (x @ used.astype(np.float32)).max() <= most:
            return model
    raise ValueError("no strength leaves so few words")


def reasons(model, x):
    """For each text, the words in it that a simple model looked at."""
    if isinstance(model, LogisticRegression):
        looked = np.repeat(model.coef_ != 0, x.shape[0], axis=0)
    else:
        tree, looked = model.tree_, np.zeros(x.shape, bool)
        rows, nodes = model.decision_path(x).nonzero()
        inner = tree.children_left[nodes] != -1
        looked[rows[inner], tree.feature[nodes[inner]]] = True
    there = x.toarray() > 0
    return [np.flatnonzero(row) for row in looked & there]


def chance_of(model):
    return lambda x: model.predict_proba(x)[:, 1]


def plain_tree(x, y):
    return DecisionTreeClassifier(random_state=1).fit(x, y)


simple = {
    (name, kind): learn(d["x"], d["y"])
    for name, d in reviews.items()
    for kind, learn in (("sparse regression", sparse_regression), ("decision tree", plain_tree))
}
gold = {key: reasons(model, reviews[key[0]]["x_new"]) for key, model in simple.items()}
pd.DataFrame(
    [
        {
            "reviews of": name,
            "model": kind,
            "right on new, %": 100 * model.score(reviews[name]["x_new"], reviews[name]["y_new"]),
            "words it used in a review": np.mean([len(g) for g in gold[name, kind]]),
            "at most": max(len(g) for g in gold[name, kind]),
        }
        for (name, kind), model in simple.items()
    ]
).round(1)
```

**Output**

| reviews of | model | right on new, % | words it used in a review | at most |
| --- | --- | --- | --- | --- |
| books | sparse regression | 61 | 1.9 | 5 |
| books | decision tree | 67.8 | 1.3 | 4 |
| DVDs | sparse regression | 68 | 2.8 | 9 |
| DVDs | decision tree | 67.8 | 1.2 | 4 |
| electronics | sparse regression | 70.5 | 2.1 | 7 |
| electronics | decision tree | 72.2 | 1.4 | 5 |
| kitchen | sparse regression | 79 | 2.7 | 8 |
| kitchen | decision tree | 77.2 | 1.4 | 4 |

## Does it find what the model used?

Two models show their own reasons: a logistic regression that looks at ten words at most, and a
decision tree. So for these it is known which words of a review were used, and the test counts how
many of them an explanation has.

At times a tree gives the same answer whatever is left out. Then there is nothing to fit, and LIME
has no words to show. In that case the authors' code returns every word of the review, which finds
all that the tree used. The table has both ways to count.

## Does an explanation find the words a model used?

<sub>**kind** python</sub>

```python
# @name Does an explanation find the words a model used?
# @timeout 1800
WIDTHS = [0.25, 0.5, 0.75, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def fit_parzen(make, x, y, words, seed=0):
    """Parzen's copy of a model: it learns the model's guesses on texts the model has not seen.
    Its width is the one that agrees best with the model on a fifth of the texts."""
    guesses = np.zeros(len(y), int)
    for part in np.array_split(np.random.default_rng(seed).permutation(len(y)), 5):
        rest = np.setdiff1d(np.arange(len(y)), part)
        guesses[part] = make(x[rest], y[rest], words)(x[part]) > 0.5
    held = np.random.default_rng(seed + 1).permutation(len(y))[: len(y) // 5]
    rest = np.setdiff1d(np.arange(len(y)), held)
    size = np.asarray(x.sum(axis=1)).ravel()
    far = size[held][:, None] + size[rest] - 2 * (x[held] @ x[rest].T).toarray()
    far -= far.min(axis=1, keepdims=True)

    def agrees(width):
        votes = np.exp(-0.5 * far / width**2)
        return np.mean((votes @ guesses[rest] > votes.sum(axis=1) / 2) == guesses[held])

    return Parzen(x, guesses, max(WIDTHS, key=agrees))


def recall(found, used):
    return np.isin(used, found).mean()


def make_simple(kind):
    def make(x, y, words):
        if kind == "sparse regression":
            return chance_of(sparse_regression(x, y))
        return chance_of(plain_tree(x, y))

    return make


def score_text(name, kind, i):
    """The share of the words the model used in one review that each explanation has."""
    x, used = reviews[name]["x_new"], gold[name, kind][i]
    words, count, model = x[i].indices, x.shape[1], chance_of(simple[name, kind])
    rng = np.random.default_rng(i)
    asked = ask_around(model, words, count, rng=rng)
    ten = fit_line(asked)[0]
    found = {
        "random": rng.permutation(words)[:10],
        "parzen": copies[name, kind].explain(words, count)[0],
        "greedy": greedy(model, words, count),
        "LIME": ten,
        "LIME, or all words if it has none": ten if len(ten) else words,
        "LIME, constant fitted": fit_line(asked, fit_constant=True)[0],
        "one word out": one_out(model, words, count)[0],
    }
    return {
        "reviews of": name,
        "model": kind,
        "review": i,
        "LIME has none": 100.0 * (len(ten) == 0),
    } | {k: 100 * recall(f, used) for k, f in found.items()}


copies = {
    (name, kind): fit_parzen(make_simple(kind), *(reviews[name][k] for k in ("x", "y", "words")))
    for name, kind in simple
}
jobs = [
    (*key, i)
    for key, used in gold.items()
    for i in range(len(used))
    if len(used[i]) and reviews[key[0]]["x_new"][i].nnz > 1
]
recalls = pd.DataFrame(side_by_side(lambda job: score_text(*job), jobs))
recalls.drop(columns="review").groupby(["reviews of", "model"], sort=False).mean().round(1)
```

**Output**

| reviews of | model | LIME has none | random | parzen | greedy | LIME | LIME, or all words if it has none | LIME, constant fitted | one word out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| books | sparse regression | 0 | 17.5 | 55.3 | 63.7 | 92.4 | 92.4 | 100 | 100 |
| books | decision tree | 10.7 | 17.7 | 80.4 | 56.1 | 86.3 | 96.9 | 88.2 | 58.3 |
| DVDs | sparse regression | 0 | 22.5 | 60.3 | 76 | 91.2 | 91.2 | 100 | 100 |
| DVDs | decision tree | 9 | 22 | 83.4 | 63.9 | 87.6 | 96.6 | 89.8 | 68.1 |
| electronics | sparse regression | 0 | 27.8 | 76.6 | 79.6 | 89.9 | 89.9 | 100 | 100 |
| electronics | decision tree | 10.2 | 29.1 | 75.4 | 60 | 86.5 | 96.6 | 87.7 | 65 |
| kitchen | sparse regression | 0 | 31.8 | 97.8 | 73.1 | 87.1 | 87.1 | 100 | 100 |
| kitchen | decision tree | 15.3 | 30.4 | 92.1 | 65.4 | 81.5 | 96.8 | 83.2 | 67.5 |

## Words found, next to the paper's

<sub>**kind** python</sub>

```python
# @name Words found, next to the paper's
import matplotlib.pyplot as plt

plt.style.use("strata")
PAPER_RECALL = {  # its figures 6 and 7
    ("books", "sparse regression"): {"random": 17.4, "parzen": 72.8, "greedy": 64.3, "LIME": 92.1},
    ("books", "decision tree"): {"random": 20.6, "parzen": 78.9, "greedy": 37.0, "LIME": 97.0},
    ("DVDs", "sparse regression"): {"random": 19.2, "parzen": 60.8, "greedy": 63.4, "LIME": 90.2},
    ("DVDs", "decision tree"): {"random": 17.4, "parzen": 80.6, "greedy": 47.6, "LIME": 97.8},
}
mean_recall = recalls.drop(columns="review").groupby(["reviews of", "model"], sort=False).mean()


def draw_recall(mean_recall):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True, layout="constrained")
    ways = [w for w in mean_recall.columns if w != "LIME has none"][::-1]
    for ax, key in zip(axes.flat, PAPER_RECALL, strict=True):
        ax.barh(ways, mean_recall.loc[key, ways], height=0.6)
        paper = PAPER_RECALL[key]
        ax.plot(list(paper.values()), list(paper), "D", color="C1")
        ax.set_title(f"{key[0]}, {key[1]} (diamonds: the paper)")
        ax.set_xlim(0, 105)
    for ax in axes[1]:
        ax.set_xlabel("words the model used that were found, %")
    return fig


draw_recall(mean_recall)
```

![cell output](results/1.png)

### One change to LIME

The line has a constant in it. The authors' experiments set it to the plain mean of the model's
answers, over all the texts asked about, near or far. If that is a little off for the near ones,
every word gets some weight to make up for it, and words that do nothing push out words that do a
little. *Constant fitted* lets the line find its own. The
[package](https://github.com/marcotcr/lime) that the authors released later does so too.

## Download word2vec's most frequent words

<sub>**kind** python</sub>

```python
# @name Download word2vec's most frequent words
import hashlib
import time
import urllib.error
import urllib.request

WORD2VEC = (
    "https://huggingface.co/NathaNn1111/word2vec-google-news-negative-300-bin/resolve/"
    "78856d4586b3a938134c9833d92139f2e056e369/GoogleNews-vectors-negative300.bin",
    69_400_000,
    "7429ba81d1171dc213206eaba701e3b90229f8182abf548a63b321c7aaf3c0c0",
)


def frequent_words(url, size, digest, count=50_000):
    """The first words of word2vec's file, the most frequent, and their 300 numbers each."""
    ask = urllib.request.Request(url, headers={"Range": f"bytes=0-{size - 1}"})
    for tries_left in (2, 1, 0):
        try:
            with urllib.request.urlopen(ask, timeout=120) as answer:
                data = answer.read(size)
            break
        except urllib.error.HTTPError as error:
            if error.code != 429 or not tries_left:
                raise
            time.sleep(100)  # asked too often: Hugging Face counts over five minutes
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{url} is not the file this notebook was made with")
    at, vectors = data.index(b"\n") + 1, {}
    for _ in range(count):
        space = data.index(b" ", at)
        word, at = data[at:space].decode(), space + 1 + 1200
        vectors[word] = np.frombuffer(data[space + 1 : at], "<f4")
    return vectors


VECTORS = frequent_words(*WORD2VEC)
len(VECTORS)
```

```json title="Output"
50000
```

## Four models to explain

<sub>**kind** python</sub>

```python
# @name Four models to explain
# @timeout 1800
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.svm import SVC


def overlap(x, texts):
    """How many words each new text shares with each known one."""
    columns = np.unique(x.indices)
    return x[:, columns].toarray() @ texts[:, columns].toarray().T


def regression(x, y, words):
    return chance_of(LogisticRegression().fit(x, y))


def neighbors(x, y, words, k=5):
    """The share of good ones among the five nearest reviews."""
    size = np.asarray(x.sum(axis=1)).ravel()

    def chance(new):
        far = size - 2 * overlap(new, x)  # and the new text's own size, the same for all
        return y[np.argpartition(far, k, axis=1)[:, :k]].mean(axis=1)

    return chance


def support_vectors(x, y, words, strength=10, width=0.001):
    """An SVM with an RBF kernel. A curve turns its score into a chance, as scikit-learn did."""
    machine = SVC(C=strength, gamma=width)
    scores = cross_val_predict(machine, x, y, cv=5, method="decision_function")
    curve = LogisticRegression(alpha=0).fit(scores[:, None], y)
    machine.fit(x, y)
    texts, size = x[machine.support_], np.asarray(x[machine.support_].sum(axis=1)).ravel()
    pull = machine.dual_coef_.toarray().ravel().astype(np.float32)

    def chance(new):
        far = np.asarray(new.sum(axis=1)) + size - 2 * overlap(new, texts)
        score = np.exp(-width * far) @ pull + machine.intercept_
        return curve.predict_proba(score[:, None])[:, 1]

    return chance


def vote_of(model):
    """A forest's chance: the mean of its trees. The same as `predict_proba`, with less around it,
    as LIME asks a million times."""
    trees = [tree.tree_ for tree in model.estimators_]
    return lambda x: sum(tree.predict(x)[:, 1] for tree in trees) / len(trees)


def forest(x, y, words, trees=1000):
    """A random forest on the mean of the words' vectors, which no one can read."""
    table = np.array([VECTORS.get(w, np.zeros(300, "<f4")) for w in words])
    known = np.array([w in VECTORS for w in words], np.float32)

    def mean(x):
        return (x @ table) / np.maximum(x @ known, 1)[:, None]

    model = RandomForestClassifier(trees, class_weight="balanced_subsample", random_state=1)
    model.fit(mean(x), y)
    vote = vote_of(model)
    return lambda new: vote(mean(new))


KINDS = {
    "regression": regression,
    "neighbors": neighbors,
    "forest": forest,
    "SVM": support_vectors,
}
models = {
    (name, kind): make(reviews[name]["x"], reviews[name]["y"], reviews[name]["words"])
    for name in ("books", "DVDs")
    for kind, make in KINDS.items()
}
```

## Should this prediction be trusted?

A quarter of all words is declared not to be trusted. A prediction deserves trust if it stays the
same without them. A simulated user sees only an explanation, takes the bad words out of it, and
says whether the prediction would hold. This repeats for 100 draws of the bad words, on 400 new
reviews of each kind and four models.

Most predictions do deserve trust, so a user who trusts everything is often right too. The paper
does not show that score. The table does.

## Should this prediction be trusted?

<sub>**kind** python</sub>

```python
# @name Should this prediction be trusted?
# @timeout 3600
def explain_all(name, kind, i):
    """Every kind of explanation of one review, and the model's own answer."""
    x, model = reviews[name]["x_new"], models[name, kind]
    words, count, rng = x[i].indices, x.shape[1], np.random.default_rng(i)
    asked = ask_around(model, words, count, rng=rng)
    return {
        "chance": model(x[i])[0],
        "LIME": fit_line(asked),
        "LIME, constant fitted": fit_line(asked, fit_constant=True),
        "parzen": model_copies[name, kind].explain(words, count),
        "one word out": one_out(model, words, count),
        "greedy": greedy(model, words, count, until_it_flips=True),
        "random": rng.permutation(words)[:10],
    }


def score_trust(good, trusted):
    """F1 on the predictions that deserve trust, the share of the others that is turned down, and
    how often the user is right about any."""
    f1 = 200 * (good & trusted).sum() / (good.sum() + trusted.sum())
    return f1, 100 * (~trusted)[~good].mean(), 100 * (good == trusted).mean()


def simulate(name, kind, rounds=100, seed=0):
    """In each round a quarter of all words is not to be trusted. A prediction deserves trust if
    it stays the same without them. A user sees only the explanation."""
    x, model, known = reviews[name]["x_new"], models[name, kind], explained[name, kind]
    before = np.array([e["chance"] for e in known]) > 0.5
    out = []
    for r in range(rounds):
        rng = np.random.default_rng([seed, r])
        bad = np.zeros(x.shape[1], bool)
        bad[rng.permutation(len(bad))[: len(bad) // 4]] = True
        good = (model(x @ sparse.diags_array((~bad).astype(np.float32)).tocsr()) > 0.5) == before
        choices = {"trust everything": np.ones(len(good), bool)}
        for how in ("greedy", "random"):  # no weights, so one bad word is enough for mistrust
            choices[how] = np.array([not bad[e[how]].any() for e in known])
        for how in ("LIME", "LIME, constant fitted", "parzen", "one word out"):
            start = [
                c + w.sum() if how.startswith("LIME") else c for _, w, c in (e[how] for e in known)
            ]
            lost = [w[bad[found]].sum() for found, w, _ in (e[how] for e in known)]
            choices[how] = (np.array(start) - lost > 0.5) == (
                before if how != "parzen" else np.array(start) > 0.5
            )
        for how, trusted in choices.items():
            out.append((name, kind, r, how, *score_trust(good, trusted)))
    return out


model_copies = {
    key: fit_parzen(KINDS[key[1]], *(reviews[key[0]][k] for k in ("x", "y", "words")))
    for key in models
}
jobs = [(*key, i) for key in models for i in range(400)]
done = side_by_side(lambda job: explain_all(*job), jobs)
explained = {
    key: [e for job, e in zip(jobs, done, strict=True) if job[:2] == key] for key in models
}
trust = pd.DataFrame(
    [row for rows in side_by_side(lambda key: simulate(*key), list(models)) for row in rows],
    columns=["reviews of", "model", "round", "user", "F1", "caught, %", "right, %"],
)
trust.pivot_table(index=["reviews of", "model"], columns="user", values="F1", sort=False).round(1)
```

**Output**

| reviews of | model | trust everything | greedy | random | LIME | LIME, constant fitted | parzen | one word out |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| books | regression | 94 | 53.5 | 11.3 | 96.5 | 96.7 | 84.1 | 96.4 |
| books | neighbors | 89.1 | 51 | 11 | 93.8 | 94.1 | 87.2 | 81.7 |
| books | forest | 95 | 38.5 | 11.3 | 96.9 | 96.9 | 90.8 | 94.4 |
| books | SVM | 93.5 | 53 | 11.3 | 96.7 | 96.7 | 85.9 | 96.5 |
| DVDs | regression | 94.4 | 49.9 | 11.1 | 97 | 97 | 85.9 | 96.6 |
| DVDs | neighbors | 90.1 | 54.3 | 11 | 93.6 | 93.8 | 90.1 | 81.7 |
| DVDs | forest | 95.7 | 43.7 | 11.1 | 97.1 | 97.1 | 87.7 | 94.4 |
| DVDs | SVM | 93.9 | 50.9 | 11.2 | 96.8 | 97 | 91.1 | 96.9 |

## Trust, next to the paper

<sub>**kind** python</sub>

```python
# @name Trust, next to the paper
PAPER_F1 = {  # its table 1
    "random": [14.6, 14.8, 14.7, 14.7, 14.2, 14.3, 14.5, 14.4],
    "parzen": [84.0, 87.6, 94.3, 92.3, 87.0, 81.7, 94.2, 87.3],
    "greedy": [53.7, 47.4, 45.0, 53.3, 52.4, 58.1, 46.6, 55.1],
    "LIME": [96.6, 94.5, 96.2, 96.7, 96.6, 91.8, 96.1, 95.6],
}
f1 = trust.pivot_table(index="user", columns=["reviews of", "model"], values="F1", sort=False)
f1 = f1[[(name, kind) for name in ("books", "DVDs") for kind in KINDS]]
paper_f1 = pd.DataFrame(PAPER_F1, index=f1.columns).T
trust_table = pd.concat({"here": f1, "the paper": paper_f1}, names=["", "user"]).round(1)
trust_table.columns = [f"{name}, {kind}" for name, kind in trust_table.columns]
trust_table.reset_index()
```

**Output**

|  | user | books, regression | books, neighbors | books, forest | books, SVM | DVDs, regression | DVDs, neighbors | DVDs, forest | DVDs, SVM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| here | trust everything | 94 | 89.1 | 95 | 93.5 | 94.4 | 90.1 | 95.7 | 93.9 |
| here | greedy | 53.5 | 51 | 38.5 | 53 | 49.9 | 54.3 | 43.7 | 50.9 |
| here | random | 11.3 | 11 | 11.3 | 11.3 | 11.1 | 11 | 11.1 | 11.2 |
| here | LIME | 96.5 | 93.8 | 96.9 | 96.7 | 97 | 93.6 | 97.1 | 96.8 |
| here | LIME, constant fitted | 96.7 | 94.1 | 96.9 | 96.7 | 97 | 93.8 | 97.1 | 97 |
| here | parzen | 84.1 | 87.2 | 90.8 | 85.9 | 85.9 | 90.1 | 87.7 | 91.1 |
| here | one word out | 96.4 | 81.7 | 94.4 | 96.5 | 96.6 | 81.7 | 94.4 | 96.9 |
| the paper | random | 14.6 | 14.8 | 14.7 | 14.7 | 14.2 | 14.3 | 14.5 | 14.4 |
| the paper | parzen | 84 | 87.6 | 94.3 | 92.3 | 87 | 81.7 | 94.2 | 87.3 |
| the paper | greedy | 53.7 | 47.4 | 45 | 53.3 | 52.4 | 58.1 | 46.6 | 55.1 |
| the paper | LIME | 96.6 | 94.5 | 96.2 | 96.7 | 96.6 | 91.8 | 96.1 | 95.6 |

## The predictions that do not deserve trust

<sub>**kind** python</sub>

```python
# @name The predictions that do not deserve trust
# F1 counts the good predictions. These are the others: how many of them a user turns down,
# and how often the user is right about any prediction.
caught = trust.groupby("user", sort=False)["caught, %"].mean().to_frame("bad ones turned down, %")
caught["F1 on the good ones"] = trust.groupby("user")["F1"].mean()
caught["right about any, %"] = trust.groupby("user")["right, %"].mean()
caught.round(1).reset_index()
```

**Output**

| user | bad ones turned down, % | F1 on the good ones | right about any, % |
| --- | --- | --- | --- |
| trust everything | 0 | 93.2 | 87.4 |
| greedy | 53.4 | 49.4 | 37.9 |
| random | 94.8 | 11.2 | 17.2 |
| LIME | 58.3 | 96 | 93.1 |
| LIME, constant fitted | 61.1 | 96.2 | 93.3 |
| parzen | 12.8 | 87.8 | 78.9 |
| one word out | 63.4 | 92.3 | 87.7 |

## Ask twice

LIME draws at random, so two runs can differ. The paper calls it "fairly robust" to that. How many
of the ten words come back?

## Ask twice, get the same words?

<sub>**kind** python</sub>

```python
# @name Ask twice, get the same words?
# @timeout 1800
def shared_words(name, kind, i, samples):
    """How many of ten words two runs share, for the paper's LIME and with the constant fitted."""
    x, model = reviews[name]["x_new"], models[name, kind]
    asked = [
        ask_around(model, x[i].indices, x.shape[1], samples, np.random.default_rng([i, run]))
        for run in range(2)
    ]
    return [
        len(np.intersect1d(*(fit_line(a, fit_constant=fitted)[0] for a in asked)))
        for fitted in (False, True)
    ]


long_enough = {
    name: np.flatnonzero(np.asarray(reviews[name]["x_new"].sum(axis=1)).ravel() >= 20)
    for name in ("books", "DVDs")
}
jobs = [
    (name, kind, i, samples)
    for name, kind in models
    for i in np.random.default_rng(0).permutation(long_enough[name])[:50]
    for samples in (1000, 5000, 15_000)
]
found = side_by_side(lambda job: shared_words(*job), jobs)
steady = pd.DataFrame(jobs, columns=["reviews of", "model", "review", "samples"])
steady[["as in the paper", "constant fitted"]] = found
steady_table = steady.pivot_table(
    index=["reviews of", "model"],
    columns="samples",
    values=["as in the paper", "constant fitted"],
    sort=False,
).round(1)
steady_table.columns = [f"{how}, {samples:,}" for how, samples in steady_table.columns]
steady_table
```

**Output**

| reviews of | model | as in the paper, 1,000 | as in the paper, 5,000 | as in the paper, 15,000 | constant fitted, 1,000 | constant fitted, 5,000 | constant fitted, 15,000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| books | regression | 7.1 | 8.3 | 9 | 7.4 | 8.6 | 9.1 |
| books | neighbors | 6 | 7.4 | 7.9 | 6.4 | 7.8 | 8.5 |
| books | forest | 6.6 | 8 | 9 | 6.9 | 8.3 | 9 |
| books | SVM | 7.4 | 8.9 | 9.2 | 7.6 | 8.9 | 9.3 |
| DVDs | regression | 7.3 | 8.6 | 9.1 | 7.5 | 8.8 | 9.1 |
| DVDs | neighbors | 6.7 | 8.3 | 8.7 | 7.1 | 8.7 | 9.2 |
| DVDs | forest | 7 | 8.5 | 9.2 | 7.4 | 8.7 | 9.1 |
| DVDs | SVM | 7.9 | 8.8 | 9.2 | 8.1 | 9 | 9.4 |

## Which model is better?

Ten artificial words are added that hint at the answer in the training reviews and not in new ones.
Two forests are then found that look equally good on held-out reviews, while one is at least 5
points better on new ones: it leans less on the artificial words. A simulated user looks at a few
explanations of each, marks the artificial words in them, and picks the model with fewer
predictions that hang on those.

Two more users need no explanations. One adds up the weight that a forest's own *importances* give
the artificial words. The other knows *the true count*: how many predictions change when the
artificial words are taken out. That is what a perfect explanation would show.

The paper picks the reviews to look at in two ways: at random, or the few whose explanations
together cover the most (*submodular*). It runs 800 pairs, this runs 240.

## Which of two models is better?

<sub>**kind** python</sub>

```python
# @name Which of two models is better?
# @timeout 3600
from joblib import Parallel, delayed

SEEN = [1, 2, 3, 5, 7, 10, 15, 20, 30]


def spoil(x, y, chances, rng):
    """Add ten artificial words, each in a given share of the bad and of the good reviews."""
    extra = np.zeros((len(y), 10), np.float32)
    for word in range(10):
        for kind, share in enumerate(chances):
            texts = np.flatnonzero(y == kind)
            extra[rng.permutation(texts)[: int(share * len(texts))], word] = 1
    return sparse.csr_matrix(sparse.hstack([x, sparse.csr_matrix(extra)], dtype=np.float32))


def two_models(d, rng, forests=50):
    """Two forests that are as right as each other on held-out reviews with the artificial words'
    false hint, while one is at least 5 points better on reviews without it."""
    while True:
        x, x_new = (
            spoil(d["x"], d["y"], (0.1, 0.2), rng),
            spoil(d["x_new"], d["y_new"], (0.1, 0.1), rng),
        )
        order = rng.permutation(len(d["y"]))
        old, held = order[320:], order[:320]
        pool = []
        for _ in range(forests):
            model = RandomForestClassifier(30, max_depth=5, random_state=int(rng.integers(2**31)))
            model.fit(x[old], d["y"][old])
            pool.append((model, model.score(x[held], d["y"][held]), model.score(x_new, d["y_new"])))
        for a in range(forests):
            for b in range(a):
                same = abs(pool[a][1] - pool[b][1]) <= 0.001
                if same and abs(pool[a][2] - pool[b][2]) >= 0.05:
                    return x[held], (pool[a], pool[b])


def pick(explained, count, how, rng):
    """Which reviews the user looks at: any, or those whose words cover the most ground."""
    if how == "random":
        return rng.permutation(len(explained))[:count]
    worth = {}
    for words, weights in explained:
        for w, v in zip(words, np.abs(weights), strict=True):
            worth[w] = worth.get(w, 0) + v
    worth, chosen, seen = {w: v**0.5 for w, v in worth.items()}, [], set()
    for _ in range(count):
        gains = [
            -1 if i in chosen else sum(worth[w] for w in words if w not in seen)
            for i, (words, _) in enumerate(explained)
        ]
        chosen.append(int(np.argmax(gains)))
        seen.update(explained[chosen[-1]][0])
    return np.array(chosen)


def mistrusted(explained, marked, start, weighted):
    """How many predictions the user would not trust, given the artificial words they saw."""
    if not weighted:
        return sum(np.isin(words, marked).any() for words, _ in explained)
    lost = np.array([weights[np.isin(words, marked)].sum() for words, weights in explained])
    return ((start > 0.5) != (start - lost > 0.5)).sum()


def one_pair(name, seed, samples=2000, repeats=10):
    """Simulated users each choose one of two models. 1 if it is the better one, 0.5 for a tie."""
    rng = np.random.default_rng([seed, len(name)])
    x, pair = two_models(reviews[name], rng)
    count, artificial = x.shape[1], np.arange(x.shape[1] - 10, x.shape[1])
    better = int(pair[1][2] > pair[0][2])
    seen = {"LIME": [], "greedy": []}
    for model, *_ in pair:
        chance = vote_of(model)
        lines = [lime(chance, t.indices, count, samples=samples, rng=rng) for t in x]
        start = np.array([c + w.sum() for _, w, c in lines])
        seen["LIME"].append(([(words, w) for words, w, _ in lines], start))
        found = [greedy(chance, t.indices, count, until_it_flips=True) for t in x]
        seen["greedy"].append(([(words, np.ones(len(words))) for words in found], None))

    def right(marks):
        return 0.5 if marks[0] == marks[1] else float(marks[better] < marks[1 - better])

    importance = [model.feature_importances_[artificial].sum() for model, *_ in pair]
    clean = x @ sparse.diags_array(np.arange(count) < count - 10, dtype=np.float32).tocsr()
    truth = [((m.predict(x) != m.predict(clean)).sum()) for m, *_ in pair]
    out = [
        (name, seed, "importances", "", 0, right(importance)),
        (name, seed, "the true count", "", 0, right(truth)),
    ]
    for how, both in seen.items():
        for way in ("submodular", "random"):
            answers = []
            for _ in range(repeats if way == "random" else 1):
                looks = [pick(e, max(SEEN), way, rng) for e, _ in both]
                if way == "random":
                    looks[1] = looks[0]  # the same reviews for both models
                answers.append(
                    [
                        right(
                            [
                                mistrusted(
                                    e, shown_words(e, look[:n], artificial), s, how == "LIME"
                                )
                                for (e, s), look in zip(both, looks, strict=True)
                            ]
                        )
                        for n in SEEN
                    ]
                )
            out += [
                (name, seed, how, way, n, r)
                for n, r in zip(SEEN, np.mean(answers, axis=0), strict=True)
            ]
    return out


def shown_words(explained, looked_at, artificial):
    """The artificial words in the explanations the user saw."""
    return np.intersect1d(np.concatenate([explained[i][0] for i in looked_at]), artificial)


PAIRS = 120
jobs = [(name, seed) for seed in range(PAIRS) for name in ("books", "DVDs")]
# In processes of their own, as small forests keep Python itself busy.
found = Parallel(n_jobs=os.cpu_count())(delayed(one_pair)(*job) for job in jobs)
choices = pd.DataFrame(
    [row for rows in found for row in rows],
    columns=["reviews of", "pair", "explanations", "picked", "seen", "right, %"],
)
choices["right, %"] *= 100
choices.pivot_table(
    index=["reviews of", "explanations", "picked"], columns="seen", values="right, %"
).round(0)
```

**Output**

| reviews of | explanations | picked | 0 | 1 | 2 | 3 | 5 | 7 | 10 | 15 | 20 | 30 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DVDs | LIME | random |  | 56 | 58 | 62 | 66 | 68 | 70 | 72 | 73 | 73 |
| DVDs | LIME | submodular |  | 71 | 73 | 75 | 72 | 73 | 74 | 73 | 73 | 73 |
| DVDs | greedy | random |  | 52 | 52 | 53 | 55 | 56 | 57 | 58 | 59 | 61 |
| DVDs | greedy | submodular |  | 43 | 42 | 45 | 49 | 53 | 54 | 58 | 57 | 59 |
| DVDs | importances |  | 78 |  |  |  |  |  |  |  |  |  |
| DVDs | the true count |  | 72 |  |  |  |  |  |  |  |  |  |
| books | LIME | random |  | 58 | 59 | 61 | 63 | 64 | 66 | 68 | 69 | 70 |
| books | LIME | submodular |  | 62 | 69 | 72 | 68 | 70 | 69 | 70 | 70 | 70 |
| books | greedy | random |  | 53 | 54 | 55 | 56 | 59 | 62 | 64 | 66 | 70 |
| books | greedy | submodular |  | 48 | 57 | 61 | 67 | 66 | 68 | 72 | 74 | 74 |
| books | importances |  | 73 |  |  |  |  |  |  |  |  |  |
| books | the true count |  | 68 |  |  |  |  |  |  |  |  |  |

## How often each user picks the better model

<sub>**kind** python</sub>

```python
# @name How often each user picks the better model
plt.style.use("strata")
SHOWN = [
    ("LIME", "submodular"),
    ("LIME", "random"),
    ("greedy", "submodular"),
    ("greedy", "random"),
]
PAPER_RIGHT = {  # its figure 8 at 10 seen, read off the axis
    "books": {
        ("LIME", "submodular"): 68,
        ("LIME", "random"): 65,
        ("greedy", "submodular"): 57,
        ("greedy", "random"): 57,
    },
    "DVDs": {
        ("LIME", "submodular"): 72,
        ("LIME", "random"): 68,
        ("greedy", "submodular"): 65,
        ("greedy", "random"): 62,
    },
}
by_look = choices.groupby(["reviews of", "explanations", "picked", "seen"])["right, %"]
right_pick = by_look.mean()


def draw_choices(right_pick):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    for ax, name in zip(axes, PAPER_RIGHT, strict=True):
        for color, (how, way) in enumerate(SHOWN):
            line = right_pick[name, how, way]
            ax.plot(line.index, line, color=f"C{color}", label=f"{how}, {way} pick")
            ax.plot(10, PAPER_RIGHT[name][how, way], "D", color=f"C{color}")
        for style, how in (("--", "importances"), (":", "the true count")):
            ax.axhline(right_pick[name, how, "", 0], color="0.5", ls=style, label=how)
        ax.set_title(f"{name} (diamonds: the paper at 10)")
        ax.set_xlabel("explanations seen")
    axes[0].set_ylabel("right model picked, %")
    axes[0].set_ylim(40, 90)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=6)
    return fig


draw_choices(right_pick)
```

![cell output](results/2.png)

## Right for the wrong reasons

The paper opens with a model that tells posts about atheism from posts about Christianity, and is
right 94% of the time. On web pages about the same two subjects it was right 57.3% of the time.
The authors then took out by hand the words that would not generalize. That list is not published,
so here the second model reads posts without their headers, quotes and last paragraphs.

## Newsgroup posts, and web pages on the same two subjects

<sub>**kind** python</sub>

```python
# @name Newsgroup posts, and web pages on the same two subjects
# @fetch news_posts https://ndownloader.figshare.com/files/5975967
# @fetch web_pages https://raw.githubusercontent.com/marcotcr/lime-experiments/0299269e44aa8dcb5c9a29ab1d78b702e6cbf122/religion_dataset.tar.gz
import tarfile

from sklearn.model_selection import GridSearchCV


def texts_in(archive, folder):
    """The text of each file in one folder of an archive, in the order of their names."""
    with tarfile.open(archive) as files:
        inside = sorted(
            (f for f in files if f.isfile() and f.name.startswith(folder)), key=lambda f: f.name
        )
        return [files.extractfile(f).read().decode("latin-1") for f in inside]


def body(post):
    """A post without its header, what it quotes, and its last paragraph, often a signature.
    The same as scikit-learn's `remove=("headers", "footers", "quotes")`."""
    quoted = r"(writes in|writes:|wrote:|says:|said:|^In article|^Quoted from|^\||^>)"
    lines = post.partition("\n\n")[2].split("\n")
    lines = "\n".join(line for line in lines if not re.search(quoted, line)).strip().split("\n")
    empty = [i for i, line in enumerate(lines) if not line.strip().strip("-")]
    return "\n".join(lines[: empty[-1]] if empty and empty[-1] else lines)


SUBJECTS = ("alt.atheism", "soc.religion.christian")
posts = {
    part: [texts_in(news_posts, f"20news-bydate-{part}/{subject}/") for subject in SUBJECTS]
    for part in ("train", "test")
}
pages = [texts_in(web_pages, f"{subject}/") for subject in ("atheism", "christianity")]


def labels(groups):
    return np.repeat(np.arange(len(groups)), [len(g) for g in groups])


def judge_posts(clean):
    """Tune an SVM on the posts, and see how often it is right on later posts and on web pages."""
    old, new = ([[clean(t) for t in group] for group in posts[p]] for p in ("train", "test"))
    counter = CountVectorizer(lowercase=False, binary=True, dtype=np.float32)
    x = counter.fit_transform(sum(old, []))
    search = GridSearchCV(SVC(), {"C": [10, 100, 1000], "gamma": [0.0001, 0.001]}, cv=5)
    search.fit(x, labels(old))
    right = search.predict(counter.transform(sum(pages, []))) == labels(pages)
    return {
        "counter": counter,
        "x": x,
        "model": search,
        "later posts": 100 * search.score(counter.transform(sum(new, [])), labels(new)),
        "atheist pages": 100 * right[labels(pages) == 0].mean(),
        "Christian pages": 100 * right[labels(pages) == 1].mean(),
    }


judged = {"as they are": judge_posts(str), "only what was written": judge_posts(body)}
posts_table = pd.DataFrame(
    [
        {"posts": name} | {k: v for k, v in kit.items() if k.endswith(("posts", "pages"))}
        for name, kit in judged.items()
    ]
)
# The paper has as many pages of either kind, so both count the same.
posts_table["web pages"] = posts_table[["atheist pages", "Christian pages"]].mean(axis=1)
posts_table["the paper, later posts"], posts_table["the paper, web pages"] = (
    [94.0, 88.6],
    [57.3, 69.0],
)
posts_table.round(1)
```

**Output**

| posts | later posts | atheist pages | Christian pages | web pages | the paper, later posts | the paper, web pages |
| --- | --- | --- | --- | --- | --- | --- |
| as they are | 93.9 | 10.3 | 99.6 | 54.9 | 94 | 57.3 |
| only what was written | 78.4 | 21 | 93.3 | 57.2 | 88.6 | 69 |

## What the newsgroup model goes by

<sub>**kind** python</sub>

```python
# @name What the newsgroup model goes by
# @timeout 1800
def words_that_count(name, how_many=60, k=6):
    """The words with the most weight in LIME's explanations of some later posts."""
    kit = judged[name]
    words = kit["counter"].get_feature_names_out()
    best = kit["model"].best_params_
    chance = support_vectors(kit["x"], labels(posts["train"]), words, best["C"], best["gamma"])
    texts = [t if name == "as they are" else body(t) for t in sum(posts["test"], [])]
    x = kit["counter"].transform(texts)
    size = np.asarray(x.sum(axis=1)).ravel()
    some = np.random.default_rng(0).permutation(np.flatnonzero((size >= 20) & (size <= 400)))
    lines = side_by_side(
        lambda i: lime(chance, x[i].indices, x.shape[1], k=k, samples=5000), some[:how_many]
    )
    weight = {}
    for found, w, _ in lines:
        for j, v in zip(found, w, strict=True):
            weight.setdefault(words[j], []).append(v)
    table = pd.DataFrame(
        [
            {
                "posts": name,
                "word": word,
                "in the explanation of, %": 100 * len(v) / how_many,
                "speaks for": "Christianity" if sum(v) > 0 else "atheism",
                "weight": np.abs(v).sum(),
            }
            for word, v in weight.items()
        ]
    )
    return table.sort_values("weight", ascending=False).head(10)


posts_words = pd.concat([words_that_count(name) for name in judged], ignore_index=True)
posts_words.round(1)
```

**Output**

| posts | word | in the explanation of, % | speaks for | weight |
| --- | --- | --- | --- | --- |
| as they are | writes | 41.7 | atheism | 1.7 |
| as they are | In | 38.3 | atheism | 1.4 |
| as they are | article | 38.3 | atheism | 1.4 |
| as they are | Re | 36.7 | atheism | 1.4 |
| as they are | rutgers | 21.7 | Christianity | 0.7 |
| as they are | Host | 15 | atheism | 0.6 |
| as they are | Posting | 13.3 | atheism | 0.5 |
| as they are | to | 33.3 | Christianity | 0.5 |
| as they are | athos | 11.7 | Christianity | 0.3 |
| as they are | thing | 8.3 | atheism | 0.2 |
| only what was written | you | 46.7 | atheism | 2.8 |
| only what was written | it | 45 | atheism | 2.6 |
| only what was written | to | 61.7 | Christianity | 2.5 |
| only what was written | God | 30 | Christianity | 2 |
| only what was written | in | 45 | Christianity | 1.6 |
| only what was written | so | 25 | atheism | 1.1 |
| only what was written | believe | 25 | Christianity | 1 |
| only what was written | It | 21.7 | Christianity | 0.7 |
| only what was written | church | 8.3 | Christianity | 0.6 |
| only what was written | that | 15 | atheism | 0.4 |

## The words with the most weight

<sub>**kind** python</sub>

```python
# @name The words with the most weight
plt.style.use("strata")


def draw_words(posts_words):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, (name, rows) in zip(axes, posts_words.groupby("posts", sort=False), strict=True):
        side = np.where(rows["speaks for"] == "Christianity", 1, -1)
        ax.barh(
            rows["word"], side * rows["weight"], height=0.6, color=np.where(side > 0, "C0", "C1")
        )
        ax.axvline(0, color="0.5", lw=1)
        ax.invert_yaxis()
        ax.set_title(f"posts, {name}")
        ax.set_xlabel("speaks for atheism   |   speaks for Christianity")
    return fig


draw_words(posts_words)
```

![cell output](results/3.png)

## Next to the paper

F1 is on the scale of the paper's table 1, and its figure 8 is read off by eye.

## What the paper says, checked

<sub>**kind** python</sub>

```python
# @name What the paper says, checked
def word(marks):
    """One mark for each thing a check looked at, as one word."""
    marks = [bool(m) for m in marks]
    if not marks:
        raise ValueError("nothing was checked")
    return "holds" if all(marks) else "in part" if any(marks) else "does not hold"


def over_90(table):
    """One mark a row: is LIME above 90, and the best of the paper's four ways?"""
    if table[["LIME", *THEIRS]].isna().any(axis=None):
        raise ValueError("a result is missing")
    return list((table["LIME"] > 90) & (table["LIME"] > table[THEIRS].max(axis=1)))


def span(scores):
    return f"{scores.min():.1f} to {scores.max():.1f}"


THEIRS = ["random", "parzen", "greedy"]
own_cases = mean_recall.loc[list(PAPER_RECALL)]
AS_CODED = "LIME, or all words if it has none"
lines_only = own_cases.xs("sparse regression", level="model")
trees_only = own_cases.xs("decision tree", level="model")

f1_of = trust.pivot_table(index=["reviews of", "model"], columns="user", values="F1", sort=False)

at_ten = right_pick.xs(10, level="seen").unstack(["explanations", "picked"])
lead_on_greedy = pd.concat(
    [at_ten["LIME", way] - at_ten["greedy", way] for way in ("submodular", "random")]
)

# The same pair of models with either way to pick reviews, so the two are compared pair by pair.
by_pair = choices[choices["explanations"] == "LIME"].pivot_table(
    index=["reviews of", "pair", "picked"], columns="seen", values="right, %"
)
gain = by_pair.xs("submodular", level="picked") - by_pair.xs("random", level="picked")
gain_error = gain.std() / len(gain) ** 0.5

shared = steady.groupby(["reviews of", "model", "samples"])[["as in the paper", "constant fitted"]]
shared = shared.mean().unstack("samples")
as_they_are, as_written = (row for _, row in posts_table.iterrows())

claims = pd.DataFrame(
    [
        (
            "LIME finds over 90% of the words a sparse regression uses, the most of four ways",
            f"{span(lines_only['LIME'])}%; next best {lines_only[THEIRS].max(axis=1).max():.1f}%",
            word(over_90(lines_only)),
        ),
        (
            "The same for a decision tree",
            f"{span(trees_only['LIME'])}%; counted as the authors' code does, "
            f"{span(trees_only[AS_CODED])}%",
            word(over_90(trees_only)),
        ),
        (
            "It tells which predictions to trust: F1 above 90, the best of four ways",
            f"F1 {span(f1_of['LIME'])}; parzen {span(f1_of['parzen'])}, "
            f"greedy {span(f1_of['greedy'])}, random {span(f1_of['random'])}",
            word(over_90(f1_of)),
        ),
        (
            "Its users choose the better of two models more often than users of greedy",
            f"{lead_on_greedy.min():+.0f} to {lead_on_greedy.max():+.0f} points, 10 seen",
            word(lead_on_greedy >= 5),
        ),
        (
            "With LIME, the submodular pick beats a random pick, most of all when few are seen",
            f"{gain[5].mean():+.1f} points at 5 seen (standard error {gain_error[5]:.1f}), "
            f"{gain[10].mean():+.1f} at 10",
            word([gain[5].mean() > 2 * gain_error[5] and gain[5].mean() > gain[10].mean() > 0]),
        ),
        (
            "It is fairly robust to its own sampling",
            f"two runs share {span(shared['as in the paper', 15_000])} of 10 words",
            word(shared["as in the paper", 15_000] >= 9),
        ),
        (
            "A model right on 94% of posts is right on 57% of web pages on the same subjects",
            f"{as_they_are['later posts']:.1f}% and {as_they_are['web pages']:.1f}%",
            word([as_they_are["later posts"] >= 90 and as_they_are["web pages"] <= 65]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| LIME finds over 90% of the words a sparse regression uses, the most of four ways | 91.2 to 92.4%; next best 76.0% | holds |
| The same for a decision tree | 86.3 to 87.6%; counted as the authors' code does, 96.6 to 96.9% | does not hold |
| It tells which predictions to trust: F1 above 90, the best of four ways | F1 93.6 to 97.1; parzen 84.1 to 91.1, greedy 38.5 to 54.3, random 11.0 to 11.3 | holds |
| Its users choose the better of two models more often than users of greedy | +2 to +20 points, 10 seen | in part |
| With LIME, the submodular pick beats a random pick, most of all when few are seen | +5.6 points at 5 seen (standard error 1.9), +3.7 at 10 | holds |
| It is fairly robust to its own sampling | two runs share 7.9 to 9.2 of 10 words | in part |
| A model right on 94% of posts is right on 57% of web pages on the same subjects | 93.9% and 54.9% | holds |

```text title="stderr"
Arrow serialization of 'as_they_are' (Series) failed (("Expected bytes, got a 'float' object", 'Conversion failed for column 0 with type object')); falling back to JSON-tagged-arrow. Direct-Arrow consumers (DuckDB/Polars) won't be able to read this artifact.
Arrow serialization of 'as_written' (Series) failed (("Expected bytes, got a 'float' object", 'Conversion failed for column 1 with type object')); falling back to JSON-tagged-arrow. Direct-Arrow consumers (DuckDB/Polars) won't be able to read this artifact.
```

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Four things were
settled later. None of them makes a verdict better for the paper:

- An explanation of a decision tree has at most ten words. Counted as the authors' code does, with
  the whole review where LIME has none, the first claim would hold in full.
- Choosing between two models has a mark for books and one for DVDs. On books LIME's lead over
  greedy is 2 and 4 points, on DVDs 13 and 20. With 120 pairs of each kind, a lead is known to
  within about 5 points either way, so the one on books may well be larger or nothing. From 15
  seen on, greedy with the submodular pick is ahead there.
- The claim about the submodular pick is about LIME, as in the paper. That it gains more at 5
  seen than at 10 was added to its mark. With greedy on DVDs it does worse than a random pick, at
  54% against 57% with 10 seen.
- The two runs that are compared for sampling noise use reviews of at least 20 words, as in a
  shorter one ten words are half of it.

A cell that says *not tested* is one that this notebook cannot answer: two claims need people, or
an eye for pictures, and for the submodular pick there was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
own = claims["verdict"]
new_kinds = mean_recall.loc[["electronics", "kitchen"]]
trusting = f1_of["LIME"] - f1_of["trust everything"]
counted = at_ten["LIME"].sub(
    right_pick.xs("importances", level="explanations").droplevel([1, 2]), 0
)

MAIN = [
    (
        "Its explanations are faithful to the model",
        "section 5.2; its figures 6 and 7",
        (
            f"words found: {span(lines_only['LIME'])}% of a regression's, "
            f"{span(trees_only['LIME'])}% of a tree's",
            word(over_90(own_cases)),
        ),
        (
            f"electronics and kitchen: {span(new_kinds['LIME'])}%; taking one word out at a time "
            f"finds {span(mean_recall['one word out'])}%",
            word(
                [(new_kinds.loc[name, "LIME"] > 90).all() for name in ("electronics", "kitchen")]
                + list(mean_recall["LIME"] >= mean_recall["one word out"])
            ),
        ),
    ),
    (
        "They help decide whether to trust a prediction",
        "section 5.3; its table 1",
        (claims["here"][2], own[2]),
        (
            f"against trusting everything: {span(trusting)} points of F1",
            word(trusting >= 1),
        ),
    ),
    (
        "They help choose the better of two models",
        "section 5.4; its figure 8",
        (claims["here"][3], own[3]),
        (
            f"against a model's own importances: {counted.min(axis=None):+.0f} to "
            f"{counted.max(axis=None):+.0f} points",
            word(counted.min(axis=1) >= 0),
        ),
    ),
    (
        "With LIME, the submodular pick beats a random pick",
        "section 5.4; its figure 8",
        (claims["here"][4], own[4]),
        NOTHING,
    ),
    (
        "It is fairly robust to its own sampling",
        "section 3.3",
        (claims["here"][5] + ", with 15,000 samples", own[5]),
        (
            f"with 5,000 samples {span(shared['as in the paper', 5000])}",
            word(shared["as in the paper", 5000] >= 9),
        ),
    ),
    (
        "Accuracy on held-out data can mislead",
        "sections 3.5, 6.1 and 6.2",
        (claims["here"][6], own[6]),
        (
            f"without headers and quotes: {as_written['later posts']:.1f}% and "
            f"{as_written['web pages']:.1f}%",
            word(
                [
                    as_written["later posts"] < as_they_are["later posts"],
                    as_written["web pages"] > as_they_are["web pages"],
                ]
            ),
        ),
    ),
    ("People choose and improve models with it", "section 6", NOTHING, NOTHING),
    ("It explains images too", "section 3.6; its figure 4", NOTHING, NOTHING),
]
main_claims = pd.DataFrame(
    [(claim, where, *here, *beyond) for claim, where, here, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
```

**Output**

| main claim | where | on its own setup | there | beyond it | beyond |
| --- | --- | --- | --- | --- | --- |
| Its explanations are faithful to the model | section 5.2; its figures 6 and 7 | words found: 91.2 to 92.4% of a regression's, 86.3 to 87.6% of a tree's | in part | electronics and kitchen: 81.5 to 89.9%; taking one word out at a time finds 58.3 to 100.0% | in part |
| They help decide whether to trust a prediction | section 5.3; its table 1 | F1 93.6 to 97.1; parzen 84.1 to 91.1, greedy 38.5 to 54.3, random 11.0 to 11.3 | holds | against trusting everything: 1.4 to 4.7 points of F1 | holds |
| They help choose the better of two models | section 5.4; its figure 8 | +2 to +20 points, 10 seen | in part | against a model's own importances: -8 to -4 points | does not hold |
| With LIME, the submodular pick beats a random pick | section 5.4; its figure 8 | +5.6 points at 5 seen (standard error 1.9), +3.7 at 10 | holds |  | not tested |
| It is fairly robust to its own sampling | section 3.3 | two runs share 7.9 to 9.2 of 10 words, with 15,000 samples | in part | with 5,000 samples 7.4 to 8.9 | does not hold |
| Accuracy on held-out data can mislead | sections 3.5, 6.1 and 6.2 | 93.9% and 54.9% | holds | without headers and quotes: 78.4% and 57.2% | holds |
| People choose and improve models with it | section 6 |  | not tested |  | not tested |
| It explains images too | section 3.6; its figure 4 |  | not tested |  | not tested |

## Use it

- **Your own model.** `lime(model, words, count)` explains one text. `model` takes a sparse matrix
  with a row for each text and a column for each word, and returns the chance of one answer for
  each row. `words` are the columns that this text has, `count` is how many there are. Back come
  the words, their weights and the constant.
- **Look for the empty answer.** When a model does not change its mind whatever is left out, there
  is nothing to explain. Say so, and do not show ten words anyway.
- **Ask twice.** Run it with two random seeds. A word that is in one explanation and not in the
  other is not worth a story.
- **Try one word out first.** For a model that adds up its words it finds the ones that count, with
  as many questions as the text has words. Where words work together, as in a tree, it misses some.
- **Cite the paper** for the method: Ribeiro, Singh and Guestrin, *"Why Should I Trust You?":
  Explaining the Predictions of Any Classifier*, KDD 2016. Cite this notebook for the check.

*Data: the [Multi-Domain Sentiment Dataset](https://www.cs.jhu.edu/~mdredze/datasets/sentiment/)
of Blitzer, Dredze and Pereira (ACL 2007), from a copy on Hugging Face; the 20 Newsgroups posts,
from scikit-learn's copy; the web pages from the
[authors' code](https://github.com/marcotcr/lime-experiments); and Google's word2vec vectors.*
