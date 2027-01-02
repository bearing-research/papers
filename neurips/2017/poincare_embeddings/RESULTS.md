# Poincaré Embeddings, rebuilt

*Poincaré Embeddings for Learning Hierarchical Representations* (Nickel and Kiela, NeurIPS 2017,
[arXiv:1705.08039](https://arxiv.org/abs/1705.08039)).

A tree grows fast: each step down has many more branches than the last. Flat space does not, so a
big tree does not fit into a few flat dimensions. The paper puts it in a ball where a step gets
longer the nearer it is to the rim, and so there is ever more room outside. Nouns are its tree: a
dog is a canine is a mammal is an animal.

Here the ball and three kinds of flat space learn all 82,115 nouns of WordNet, and are asked to
give the tree back, to guess links that were left out, and to say how much one word is a kind of
another. The third kind of flat space is left out of the last of these.

## The tree

WordNet says of each noun what it is a kind of, and so, step by step, everything above it. All those
pairs are learned, 743,241 of them, the same count as in the paper.

## The nouns of WordNet

<sub>**kind** python</sub>

```python
# @name The nouns of WordNet
# @fetch wordnet_file https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/wordnet.zip
import zipfile

import numpy as np
import pandas as pd


def read_nouns(path):
    """Each meaning of a noun: its words, and the meanings right above it, as WordNet's
    own file has them. `@` is a kind of, `@i` a case of."""
    with zipfile.ZipFile(path) as box:
        lines = box.read("wordnet/data.noun").decode().splitlines()
    words, above, place = [], [], {}
    for line in lines:
        if line.startswith("  "):
            continue
        parts = line.split(" | ")[0].split()
        many = int(parts[3], 16)
        place[parts[0]] = len(words)
        words.append([w.lower() for w in parts[4 : 4 + 2 * many : 2]])
        rest = parts[5 + 2 * many :]
        above.append([rest[n + 1] for n in range(0, len(rest), 4) if rest[n] in ("@", "@i")])
    return words, [[place[one] for one in some] for some in above]


words, above = read_nouns(wordnet_file)


def all_above(number, known):
    """Everything above a meaning, however far."""
    if number not in known:
        known[number] = set().union(*({up} | all_above(up, known) for up in above[number]))
    return known[number]


known = {}
links = np.array(
    [(low, up) for low in range(len(words)) for up in sorted(all_above(low, known))], np.int32
)
# How many steps a meaning is below the top, by the shortest way.
depth = np.full(len(words), -1)
top = [n for n, ups in enumerate(above) if not ups]
depth[top] = 0
while (depth < 0).any():
    for number, ups in enumerate(above):
        near = [depth[up] for up in ups if depth[up] >= 0]
        if near and (depth[number] < 0 or min(near) + 1 < depth[number]):
            depth[number] = min(near) + 1
pd.DataFrame(
    {"nouns": [len(words)], "pairs, one a kind of the other": [len(links)], "tops": [len(top)]}
)
```

**Output**

| nouns | pairs, one a kind of the other | tops |
| --- | --- | --- |
| 82115 | 743241 | 1 |

## Learning a place for each noun

Take a pair, such as dog and mammal, and ten nouns that are not above a dog. The dog should lie
nearer to the mammal than to those. Each of the twelve is moved a little, and then the next pair
comes. In the ball the move is made smaller near the rim, where distances are long.

How good the places are is asked noun by noun. Put all others in order of distance: do the ones
above it come first? The score, **MAP**, is 1 when they all do.

## Three kinds of space

<sub>**kind** python</sub>

```python
# @name Three kinds of space
import numba as nb

BALL, FLAT, SHIFTED = 0, 1, 2
RIM = 1 - 1e-5


@nb.njit(nogil=True, fastmath=True)
def apart(kind, u, v, shift):
    """How far apart two places are. In the ball, a step near the rim is a long way. In flat space
    it is the square of the distance, as in the paper, with a shift for the third kind."""
    square = lu = lv = 0.0
    for k in range(len(u)):
        square += (u[k] - v[k] + shift[k]) ** 2
        lu += u[k] ** 2
        lv += v[k] ** 2
    if kind != BALL:
        return square
    return np.arccosh(1 + 2 * square / ((1 - lu) * (1 - lv)))


@nb.njit(nogil=True, fastmath=True)
def move(kind, place, slope, size, most):
    """One step down the slope, which near the rim is a short one, and back inside if it left."""
    length = 0.0
    for k in range(len(place)):
        length += place[k] ** 2
    if kind == BALL:
        size *= (1 - length) ** 2 / 4
    length = 0.0
    for k in range(len(place)):
        place[k] -= size * slope[k]
        length += place[k] ** 2
    if length >= most**2:
        place *= most / np.sqrt(length)


@nb.njit(nogil=True)
def is_above(ups, one):
    """Whether a meaning is among those above another, which are in order."""
    at = np.searchsorted(ups, one)
    return at < len(ups) and ups[at] == one


@nb.njit(nogil=True, fastmath=True)
def slopes_of(kind, u, others, places, shift, far, slopes, mine, on_shift):
    """For one noun and a true relative followed by strangers: how the loss, which is how little the
    true one stands out as the nearest, changes with every place."""
    size = len(u)
    lengths, bends = np.empty(len(others)), np.empty(len(others))
    lu = 0.0
    for k in range(size):
        lu += u[k] ** 2
    for n in range(len(others)):
        v = places[others[n]]
        square = lv = 0.0
        for k in range(size):
            square += (u[k] - v[k] + shift[k]) ** 2
            lv += v[k] ** 2
        far[n], lengths[n] = square, lv
        if kind == BALL:
            bends[n] = 1 + 2 * square / ((1 - lu) * (1 - lv))
            far[n] = np.log(bends[n] + np.sqrt(bends[n] ** 2 - 1))
    share = np.exp(far.min() - far)
    share /= share.sum()
    mine[:], on_shift[:] = 0, 0
    for n in range(len(others)):
        v = places[others[n]]
        grow = (n == 0) - share[n]
        if kind != BALL:
            for k in range(size):
                part = 2 * grow * (u[k] - v[k] + shift[k])
                mine[k] += part
                slopes[n, k] = -part
                on_shift[k] += part
            continue
        a, b = 1 - lu, 1 - lengths[n]
        # How the distance grows with a place: a part along the place itself and one toward the other.
        by = grow * 4 / (a * b * np.sqrt(max(bends[n] ** 2 - 1, 1e-15)))
        square = (bends[n] - 1) * a * b / 2
        for k in range(size):
            mine[k] += by * ((1 + square / a) * u[k] - v[k])
            slopes[n, k] = by * ((1 + square / b) * v[k] - u[k])


@nb.njit(nogil=True, fastmath=True)
def learn(kind, links, begins, size, rounds, unlike, most, slow, seed, places, shift):
    """Each noun is drawn to one above it and away from some it has nothing to do with. The first
    rounds are ten times slower, to find a good layout near the middle. In the last quarter the
    steps shrink to nothing."""
    np.random.seed(seed)
    many, factors = places.shape
    others, far = np.empty(unlike + 1, np.int64), np.empty(unlike + 1)
    slopes, mine, on_shift = np.empty((unlike + 1, factors)), np.empty(factors), np.empty(factors)
    for turn in range(rounds):
        pace = size / 10 if turn < slow else size * min(1, 4 * (1 - turn / rounds))
        for number in np.random.permutation(len(links)):
            low = links[number, 0]
            ups = links[begins[low] : begins[low + 1], 1]
            others[0] = links[number, 1]
            for n in range(1, unlike + 1):
                one = np.random.randint(many)
                while one == low or is_above(ups, one):
                    one = np.random.randint(many)
                others[n] = one
            slopes_of(kind, places[low], others, places, shift, far, slopes, mine, on_shift)
            move(kind, places[low], mine, pace, most)
            for n in range(unlike + 1):
                move(kind, places[others[n]], slopes[n], pace, most)
            if kind == SHIFTED:
                for k in range(factors):
                    shift[k] -= pace * on_shift[k]


@nb.njit(nogil=True, fastmath=True)
def judged(kind, places, shift, which, links, begins, asked, asked_begins):
    """For each of these nouns, all others in order of distance: how well those asked about come
    before the strangers (average precision), and at what place among strangers each comes. The
    rest of what is above the noun does not count."""
    scores, place_sum, counted = np.zeros(len(which)), 0.0, 0
    for at in range(len(which)):
        low = which[at]
        ups = links[begins[low] : begins[low + 1], 1]
        wanted = asked[asked_begins[low] : asked_begins[low + 1], 1]
        near = np.empty(len(wanted))
        for n in range(len(wanted)):
            near[n] = apart(kind, places[low], places[wanted[n]], shift)
        near.sort()
        before = np.zeros(len(wanted) + 1)
        nth = 0
        for one in range(len(places)):
            if nth < len(ups) and ups[nth] == one:
                nth += 1
            elif one != low:
                far = apart(kind, places[low], places[one], shift)
                if far < near[-1]:
                    before[np.searchsorted(near, far, side="right")] += 1
        total = 0.0
        for n in range(len(wanted)):
            total += before[n]
            scores[at] += (n + 1) / (n + 1 + total) / len(wanted)
            place_sum += total + 1
            counted += 1
    return scores.mean(), place_sum / counted


def starts_of(links, many):
    """Where the links of each noun begin. They are in order of the noun."""
    return np.r_[0, np.cumsum(np.bincount(links[:, 0], minlength=many))]


def embed(kind, links, many, size, factors, rounds, unlike=10, most=RIM, slow=10, seed=0):
    """Places for all nouns, from a tiny cloud around the middle."""
    places = np.random.default_rng(seed).uniform(-0.001, 0.001, (many, factors))
    shift = np.zeros(factors)
    learn(
        kind, links, starts_of(links, many), size, rounds, unlike, most, slow, seed, places, shift
    )
    return places, shift


def rebuilt(kind, links, begins, places, shift, which):
    """How well the places give back the links they were learned from."""
    return judged(kind, places, shift, which, links, begins, links, begins)
```

## All 82,115 nouns in a few dimensions

<sub>**kind** python</sub>

```python
# @name All 82,115 nouns in a few dimensions
# @timeout 14400
# The ball, flat space kept inside a ball of the same size as the paper's numbers seem to come from,
# flat space let free, and flat space with a shift. Steps and rounds were chosen on short trials.
# Each place is judged on 5,000 nouns drawn by chance.
from concurrent.futures import ThreadPoolExecutor

SPACES = {
    "ball": (BALL, RIM, 0.15),
    "flat, kept in": (FLAT, 1.0, 0.3),
    "flat, free": (FLAT, 1e9, 0.1),
    "flat with a shift": (SHIFTED, 1e9, 0.01),
}
RUNS = {
    ("ball", 5): 1500,
    ("flat with a shift", 5): 1500,
    ("ball", 10): 600,
    ("ball", 50): 300,
    ("flat, free", 50): 300,
    ("flat, free", 10): 300,
    ("flat, free", 5): 300,
    ("flat with a shift", 10): 600,
    ("flat, kept in", 200): 100,
    ("flat, kept in", 10): 100,
    ("flat, kept in", 5): 100,
}
begins = starts_of(links, len(words))
judged_on = np.random.default_rng(0).choice(np.flatnonzero(np.diff(begins)), 5000, replace=False)


def placed(run):
    space, factors = run
    kind, most, size = SPACES[space]
    return embed(kind, links, len(words), size, factors, RUNS[run], most=most)


with ThreadPoolExecutor(4) as pool:
    noun_places = dict(zip(RUNS, pool.map(placed, RUNS), strict=True))
    found = pool.map(
        lambda run: rebuilt(SPACES[run[0]][0], links, begins, *noun_places[run], judged_on), RUNS
    )
noun_runs = pd.DataFrame(
    [(*run, RUNS[run], *scores) for run, scores in zip(RUNS, found, strict=True)],
    columns=["space", "dimensions", "rounds", "MAP", "mean rank"],
).sort_values(["dimensions", "space"], ignore_index=True)
noun_runs
```

**Output**

| space | dimensions | rounds | MAP | mean rank |
| --- | --- | --- | --- | --- |
| ball | 5 | 1500 | 0.7026 | 43.06 |
| flat with a shift | 5 | 1500 | 0.505 | 16.99 |
| flat, free | 5 | 300 | 0.01711 | 3479 |
| flat, kept in | 5 | 100 | 0.01115 | 3825 |
| ball | 10 | 600 | 0.7529 | 26.25 |
| flat with a shift | 10 | 600 | 0.6385 | 9.784 |
| flat, free | 10 | 300 | 0.02859 | 1461 |
| flat, kept in | 10 | 100 | 0.03729 | 2407 |
| ball | 50 | 300 | 0.7535 | 19.85 |
| flat, free | 50 | 300 | 0.6422 | 5.684 |
| flat, kept in | 200 | 100 | 0.209 | 1211 |

## A smaller tree

The mammals are a tree of their own, small enough to learn for long, and to draw.

## The mammals alone

<sub>**kind** python</sub>

```python
# @name The mammals alone
# @timeout 7200
# The paper's own small tree, which can be learned for as long as it takes: 1,500 rounds (300 with
# 200 dimensions). The best of three step sizes for each space.
mammal = next(n for n, some in enumerate(words) if some[0] == "mammal" and len(above[n]) == 1)
inside = np.array(sorted({mammal} | {low for low, up in links if up == mammal}))
number_of = np.full(len(words), -1)
number_of[inside] = np.arange(len(inside))
mammal_links = number_of[links]
mammal_links = mammal_links[(mammal_links >= 0).all(1)].astype(np.int32)
mammal_begins = starts_of(mammal_links, len(inside))
low_mammals = np.flatnonzero(np.diff(mammal_begins))
PLANS = [
    (space, factors, size)
    for space, sizes in {
        "ball": (0.03, 0.1, 0.3),
        "flat, kept in": (0.01, 0.03, 0.1),
        "flat, free": (0.01, 0.03, 0.1),
        "flat with a shift": (0.01, 0.03, 0.1),
    }.items()
    for factors in (
        (2, 5, 10) if space == "ball" else (5, 10, 200) if "shift" not in space else (5, 10)
    )
    for size in sizes
]


def tried(plan):
    space, factors, size = plan
    kind, most, _ = SPACES[space]
    rounds = 300 if factors == 200 else 1500
    places, shift = embed(kind, mammal_links, len(inside), size, factors, rounds, most=most)
    return places, rebuilt(kind, mammal_links, mammal_begins, places, shift, low_mammals)


with ThreadPoolExecutor(4) as pool:
    tries = dict(zip(PLANS, pool.map(tried, PLANS), strict=True))
mammal_runs = pd.DataFrame(
    [(*plan, *scores) for plan, (_, scores) in tries.items()],
    columns=["space", "dimensions", "step size", "MAP", "mean rank"],
)
mammal_best = mammal_runs.loc[
    mammal_runs.groupby(["space", "dimensions"], sort=False)["MAP"].idxmax()
]
mammal_map = max(
    (plan for plan in PLANS if plan[:2] == ("ball", 2)), key=lambda plan: tries[plan][1][0]
)
mammal_places = tries[mammal_map][0]
mammal_best.reset_index(drop=True)
```

**Output**

| space | dimensions | step size | MAP | mean rank |
| --- | --- | --- | --- | --- |
| ball | 2 | 0.03 | 0.7266 | 2.857 |
| ball | 5 | 0.1 | 0.9479 | 1.47 |
| ball | 10 | 0.1 | 0.9629 | 1.247 |
| flat, kept in | 5 | 0.1 | 0.1497 | 78.21 |
| flat, kept in | 10 | 0.1 | 0.2349 | 49.74 |
| flat, kept in | 200 | 0.03 | 0.4018 | 29.68 |
| flat, free | 5 | 0.1 | 0.1589 | 73.05 |
| flat, free | 10 | 0.03 | 0.3236 | 17.58 |
| flat, free | 200 | 0.1 | 0.9928 | 1.009 |
| flat with a shift | 5 | 0.03 | 0.9977 | 1.013 |
| flat with a shift | 10 | 0.1 | 1 | 1 |

## A tree in a disk

<sub>**kind** python</sub>

```python
# @name A tree in a disk
import matplotlib.pyplot as plt


def line_between(one, other, steps=40):
    """The shortest way between two places of the ball, which bends toward the middle."""
    a, b = complex(*one), complex(*other)
    turned = (b - a) / (1 - a.conjugate() * b)
    along = np.tanh(np.linspace(0, 1, steps) * np.arctanh(min(abs(turned), 1 - 1e-12)))
    way = along * turned / abs(turned)
    way = (way + a) / (1 + a.conjugate() * way)
    return way.real, way.imag


def draw_mammals():
    plt.style.use("strata")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7), layout="constrained", width_ratios=(1, 1)
    )
    left.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.6"))
    for low, number in enumerate(inside):
        for up in above[number]:
            if number_of[up] >= 0:
                left.plot(
                    *line_between(mammal_places[low], mammal_places[number_of[up]]),
                    color="#3b82f6",
                    lw=0.4,
                    alpha=0.6,
                )
    below = np.bincount(mammal_links[:, 1], minlength=len(inside))
    left.plot(*mammal_places.T, ".", color="0.25", ms=2)
    for one in np.argsort(-below)[:16]:
        left.annotate(
            words[inside[one]][0].replace("_", " "),
            mammal_places[one],
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "0.8", "alpha": 0.9},
        )
    left.set(
        title=f"{len(inside):,} mammals in two dimensions", xticks=[], yticks=[], aspect="equal"
    )
    left.axis("off")
    right.set_title("All nouns: how well the places give back the tree")
    wide = noun_runs.pivot(index="dimensions", columns="space", values="MAP")
    for space, color in zip(SPACES, ("#3b82f6", "#a8a29e", "#c2410c", "#6d28d9"), strict=True):
        some = wide[space].dropna()
        right.plot(some.index.astype(str), some, "o-", color=color, label=space)
    right.set(xlabel="dimensions", ylabel="MAP", ylim=(0, 1))
    right.legend()
    return fig


draw_mammals()
```

![cell output](results/1.png)

## Links it has not seen

## Links left out

<sub>**kind** python</sub>

```python
# @name Links left out
# @timeout 14400
# One link in twenty is left out of the learning, as long as it has neither a top nor a noun with
# nothing below it, as in the paper, and the places have to put it ahead of strangers.
in_use = np.zeros(len(words), bool)
in_use[links[:, 1]] = True
middling = in_use[links[:, 0]] & (depth[links[:, 1]] > 0)
left_out = middling & (
    np.random.default_rng(1).random(len(links)) < 0.05 * len(links) / middling.sum()
)
kept_links, asked_links = links[~left_out], links[left_out]
kept_begins, asked_begins = (starts_of(some, len(words)) for some in (kept_links, asked_links))
asked_nouns = np.flatnonzero(np.diff(asked_begins))
asked_nouns = np.random.default_rng(2).permutation(asked_nouns)[:5000]
LINK_RUNS = {
    ("ball", 10): 300,
    ("ball", 5): 300,
    ("flat with a shift", 10): 300,
    ("flat with a shift", 5): 300,
    ("flat, free", 10): 300,
    ("flat, free", 5): 300,
    ("flat, kept in", 10): 100,
    ("flat, kept in", 5): 100,
}


def foretold(run):
    space, factors = run
    kind, most, size = SPACES[space]
    places, shift = embed(kind, kept_links, len(words), size, factors, LINK_RUNS[run], most=most)
    return judged(kind, places, shift, asked_nouns, links, begins, asked_links, asked_begins)


with ThreadPoolExecutor(4) as pool:
    found = pool.map(foretold, LINK_RUNS)
link_runs = pd.DataFrame(
    [(*run, *scores) for run, scores in zip(LINK_RUNS, found, strict=True)],
    columns=["space", "dimensions", "MAP", "mean rank"],
).sort_values(["dimensions", "space"], ignore_index=True)
print(f"{len(asked_links):,} links left out of {middling.sum():,} that could be")
link_runs
```

**Output**

| space | dimensions | MAP | mean rank |
| --- | --- | --- | --- |
| ball | 5 | 0.4653 | 69.88 |
| flat with a shift | 5 | 0.2425 | 96.11 |
| flat, free | 5 | 0.01533 | 3755 |
| flat, kept in | 5 | 0.011 | 3455 |
| ball | 10 | 0.5655 | 45.1 |
| flat with a shift | 10 | 0.3393 | 53.22 |
| flat, free | 10 | 0.03661 | 1845 |
| flat, kept in | 10 | 0.03657 | 2150 |

```text title="stdout"
37,226 links left out of 127,583 that could be
```

## Words that people judged

Nothing in the learning says which of two nouns is the more general one. But general nouns have to
be near everything below them, and the middle of the ball is the place for that.

## How much is one word a kind of another?

<sub>**kind** python</sub>

```python
# @name How much is one word a kind of another?
# @fetch pairs_file https://raw.githubusercontent.com/facebookresearch/hypernymysuite/6891e0eb14edc1abcaa613cadd44a41f5811fae4/data/hyperlex_rnd.tsv
# HyperLex: 2,163 pairs of nouns, each marked by people for how much the first is a kind of the
# second. The paper's score takes the distance, and punishes it when the second lies farther out
# than the first. A word with several meanings stands for the two that lie nearest each other; the
# paper does not say what it does there.
PUNISHED = 1000
people = pd.read_csv(pairs_file, sep="\t")
people = people[people["pos"] == "N"].reset_index(drop=True)
meanings = {}
for number, some in enumerate(words):
    for one in some:
        meanings.setdefault(one, []).append(number)


def together(one, other):
    """Rank correlation."""
    return pd.Series(one).rank().corr(pd.Series(other).rank())


def kind_score(space, first, second):
    places, shift = noun_places[space, 5]
    kind = SPACES[space][0]
    options = [
        (apart(kind, places[u], places[v], shift), u, v)
        for u in meanings[first]
        for v in meanings[second]
    ]
    far, u, v = min(options)
    lower = np.linalg.norm(places[v]) - np.linalg.norm(places[u])
    return -(1 + PUNISHED * lower) * (far if kind == BALL else np.sqrt(far))


known_pairs = people[people["word1"].isin(meanings) & people["word2"].isin(meanings)]
rows = []
below = np.bincount(links[:, 1], minlength=len(words))
some_below = below > 0
for space in ("ball", "flat, kept in", "flat, free"):
    scores = [kind_score(space, *pair) for pair in zip(known_pairs["word1"], known_pairs["word2"])]
    agree = together(scores, known_pairs["score"].to_numpy())
    places = noun_places[space, 5][0]
    deep = together(np.linalg.norm(places, axis=1), depth)
    broad = -together(np.linalg.norm(places[some_below], axis=1), below[some_below])
    rows.append((space, agree, deep, broad))
at_rim = (np.linalg.norm(noun_places["ball", 5][0], axis=1) > 1 - 1.5 * (1 - RIM)).mean()
print(f"{at_rim:.0%} of the nouns in the ball lie against its rim, as far out as they may go")
print(f"{len(known_pairs):,} of {len(people):,} pairs have both words in WordNet")
kind_table = pd.DataFrame(
    rows,
    columns=[
        "space",
        "agrees with people",
        "distance from the middle goes with depth",
        "the more nouns below, the nearer the middle",
    ],
)
kind_table
```

**Output**

| space | agrees with people | distance from the middle goes with depth | the more nouns below, the nearer the middle |
| --- | --- | --- | --- |
| ball | 0.5566 | 0.09343 | 0.7052 |
| flat, kept in | 0.467 | 0.01043 | 0.143 |
| flat, free | 0.188 | 0.1824 | 0.02105 |

```text title="stdout"
81% of the nouns in the ball lie against its rim, as far out as they may go
2,163 of 2,163 pairs have both words in WordNet
```

## Next to the paper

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


maps = noun_runs.set_index(["space", "dimensions"])["MAP"]
link_maps = link_runs.set_index(["space", "dimensions"])["MAP"]
small_maps = mammal_best.set_index(["space", "dimensions"])["MAP"]
kinds = kind_table.set_index("space")
agreed = kinds["agrees with people"]
deep = kinds["distance from the middle goes with depth"]
FEW = (5, 10)


def side_by_side(table, one, other, dimensions=FEW):
    return ", ".join(f"{table[one, n]:.3f} and {table[other, n]:.3f} at {n}" for n in dimensions)


claims = pd.DataFrame(
    [
        (
            "In few dimensions it rebuilds the noun tree far better than flat space",
            f"all nouns, MAP of the ball and of flat space kept in: "
            f"{side_by_side(maps, 'ball', 'flat, kept in')}",
            word(maps["ball", n] >= 2 * maps["flat, kept in", n] for n in FEW),
        ),
        (
            "With 5 dimensions it beats flat space with 200",
            f"all nouns: {maps['ball', 5]:.3f} and {maps['flat, kept in', 200]:.3f}",
            word([maps["ball", 5] > maps["flat, kept in", 200]]),
        ),
        (
            "It reaches a MAP of about 0.8 with 5 dimensions",
            f"all nouns, {RUNS['ball', 5]:,} rounds, 0.75 is asked for: {maps['ball', 5]:.3f}",
            word([maps["ball", 5] >= 0.75]),
        ),
        (
            "It foretells links left out better than flat space",
            f"MAP of the ball and of flat space kept in: "
            f"{side_by_side(link_maps, 'ball', 'flat, kept in')}",
            word(link_maps["ball", n] >= 1.5 * link_maps["flat, kept in", n] for n in FEW),
        ),
        (
            "General words end up near the middle and special ones at the rim",
            f"distance from the middle and depth in the tree: rank correlation {deep['ball']:.2f}",
            word([deep["ball"] >= 0.5]),
        ),
        (
            "It tells how far one word is a kind of another better than flat space",
            f"HyperLex: rank correlation {agreed['ball']:.3f} and {agreed['flat, kept in']:.3f}",
            word([agreed["ball"] >= agreed["flat, kept in"] + 0.05, agreed["ball"] >= 0.45]),
        ),
        (
            "It beats flat space on networks of authors, in few dimensions",
            "the networks were not looked at",
            "not tested",
        ),
        (
            "It beats a flat space with a shift as well",
            f"all nouns, MAP: {side_by_side(maps, 'ball', 'flat with a shift')}",
            word(maps["ball", n] > maps["flat with a shift", n] for n in FEW),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| In few dimensions it rebuilds the noun tree far better than flat space | all nouns, MAP of the ball and of flat space kept in: 0.703 and 0.011 at 5, 0.753 and 0.037 at 10 | holds |
| With 5 dimensions it beats flat space with 200 | all nouns: 0.703 and 0.209 | holds |
| It reaches a MAP of about 0.8 with 5 dimensions | all nouns, 1,500 rounds, 0.75 is asked for: 0.703 | does not hold |
| It foretells links left out better than flat space | MAP of the ball and of flat space kept in: 0.465 and 0.011 at 5, 0.566 and 0.037 at 10 | holds |
| General words end up near the middle and special ones at the rim | distance from the middle and depth in the tree: rank correlation 0.09 | does not hold |
| It tells how far one word is a kind of another better than flat space | HyperLex: rank correlation 0.557 and 0.467 | holds |
| It beats flat space on networks of authors, in few dimensions | the networks were not looked at | not tested |
| It beats a flat space with a shift as well | all nouns, MAP: 0.703 and 0.505 at 5, 0.753 and 0.639 at 10 | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **Fewer rounds.** The ball and flat space with a shift go through all the nouns 1,500 times in 5
  dimensions, as the authors' published script does for the ball, and 600 times in 10. The rest gets
  100 to 300 rounds. The paper does not say how often. The script takes 50 wrong nouns next to each
  right one, where the paper and this notebook take 10.
- **More rounds after a look.** In 5 dimensions the ball first had 600 rounds and the shift 300.
  They came to 0.681 and 0.443. With the added rounds most nouns have moved all the way out
  to the rim, and depth can no longer be read from the distance: its rank correlation was 0.41
  before.
- **A sample to judge by.** MAP is the mean over 5,000 nouns drawn by chance, not over all of them.
- **Words with several meanings** stand for the two meanings that lie nearest each other.
- **Three questions beyond the paper came after the first result**: flat space let free on the
  mammals, how many nouns lie below, and the shift on the mammals.
- **No networks of authors**, for lack of time.

A cell that says *not tested* is one where there was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
WHERE = (
    "abstract; section 4.1; table 1",
    "section 4.1; table 1",
    "section 4.1; table 1",
    "section 4.1; table 1",
    "section 3; figure 2",
    "section 4.3; table 3",
    "section 4.2; table 2",
    "section 4.1; table 1",
)
broad = kinds.loc["ball", "the more nouns below, the nearer the middle"]
BEYOND = {
    0: (
        "with flat space let free of its bounds: "
        + side_by_side(maps, "ball", "flat, free", (5, 10, 50)),
        word(maps["ball", n] >= maps["flat, free", n] + 0.02 for n in (5, 10, 50)),
    ),
    1: (
        "with flat space let free of its bounds, mammals: "
        f"{small_maps['ball', 5]:.3f} and {small_maps['flat, free', 200]:.3f}",
        word([small_maps["ball", 5] > small_maps["flat, free", 200]]),
    ),
    4: (
        "of the nouns with others below them, do those with more lie nearer the middle? "
        f"rank correlation {broad:.2f}",
        word([broad >= 0.5]),
    ),
    7: (
        f"on the mammals, learned to the end: {side_by_side(small_maps, 'ball', 'flat with a shift')}",
        word(small_maps["ball", n] > small_maps["flat with a shift", n] for n in FEW),
    ),
}
main_claims = pd.DataFrame(
    [
        (says, where, here, there, *BEYOND.get(n, NOTHING))
        for n, ((says, here, there), where) in enumerate(
            zip(claims.itertuples(index=False), WHERE, strict=True)
        )
    ],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
```

**Output**

| main claim | where | on its own setup | there | beyond it | beyond |
| --- | --- | --- | --- | --- | --- |
| In few dimensions it rebuilds the noun tree far better than flat space | abstract; section 4.1; table 1 | all nouns, MAP of the ball and of flat space kept in: 0.703 and 0.011 at 5, 0.753 and 0.037 at 10 | holds | with flat space let free of its bounds: 0.703 and 0.017 at 5, 0.753 and 0.029 at 10, 0.754 and 0.642 at 50 | holds |
| With 5 dimensions it beats flat space with 200 | section 4.1; table 1 | all nouns: 0.703 and 0.209 | holds | with flat space let free of its bounds, mammals: 0.948 and 0.993 | does not hold |
| It reaches a MAP of about 0.8 with 5 dimensions | section 4.1; table 1 | all nouns, 1,500 rounds, 0.75 is asked for: 0.703 | does not hold |  | not tested |
| It foretells links left out better than flat space | section 4.1; table 1 | MAP of the ball and of flat space kept in: 0.465 and 0.011 at 5, 0.566 and 0.037 at 10 | holds |  | not tested |
| General words end up near the middle and special ones at the rim | section 3; figure 2 | distance from the middle and depth in the tree: rank correlation 0.09 | does not hold | of the nouns with others below them, do those with more lie nearer the middle? rank correlation 0.71 | holds |
| It tells how far one word is a kind of another better than flat space | section 4.3; table 3 | HyperLex: rank correlation 0.557 and 0.467 | holds |  | not tested |
| It beats flat space on networks of authors, in few dimensions | section 4.2; table 2 | the networks were not looked at | not tested |  | not tested |
| It beats a flat space with a shift as well | section 4.1; table 1 | all nouns, MAP: 0.703 and 0.505 at 5, 0.753 and 0.639 at 10 | holds | on the mammals, learned to the end: 0.948 and 0.998 at 5, 0.963 and 1.000 at 10 | does not hold |

## Use it

- **Use the ball when you must stay small.** In a few dimensions it holds a big tree far better
  than flat space does. With room to spare, flat space is simpler.
- **Check how the flat side was done.** It makes a great difference whether flat places may move as
  far as they like.
  [Bansal and Benton, 2021](https://arxiv.org/abs/2109.07488) found that before this notebook did.
- **Further on.** [De Sa and others, 2018](https://arxiv.org/abs/1804.03329) work out what a ball
  can hold, and build a tree into one without learning.
- **Ready-made.** The authors' [code](https://github.com/facebookresearch/poincare-embeddings), in
  PyTorch.
- **Cite the paper** for the idea: Nickel and Kiela, *Poincaré Embeddings for Learning Hierarchical
  Representations*, NeurIPS 2017. Cite this notebook for the check.

*Data: WordNet 3.0, of Princeton University.*
