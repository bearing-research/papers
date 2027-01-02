# Neural Collaborative Filtering, rebuilt

*Neural Collaborative Filtering* (He, Liao, Zhang, Nie, Hu and Chua, WWW 2017,
[arXiv:1708.05031](https://arxiv.org/abs/1708.05031)).

To guess which film somebody will like, one gives each person and each film a list of numbers and
multiplies the two. The paper asks why it should be a multiplication, puts a small network in its
place, and joins the two. It is one of the most cited papers on recommending.

It is also one of the most argued about. Rendle and others
([2020](https://arxiv.org/abs/2005.09683)) tuned the plain multiplication with care, and it won.
Here both sides run on the same films, from the same split, chosen in the same way.

## A million ratings

MovieLens: 6,040 people, 3,706 films, a million ratings. Only whether somebody rated a film counts,
not the stars. For each person the last film is left out, and has to come among the first ten of
100, the other 99 being films that person never rated. The split and the 99 are the authors' own
files.

One more film of each person, drawn by chance, is held back to choose settings and to decide when to
stop, as in the paper.

## Who rated what

<sub>**kind** python</sub>

```python
# @name Who rated what
# @fetch seen_file https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/4aab159e81c44b062c091bdaed0ab54ac632371f/Data/ml-1m.train.rating
# @fetch left_out_file https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/4aab159e81c44b062c091bdaed0ab54ac632371f/Data/ml-1m.test.negative
import numpy as np
import pandas as pd

seen_all = pd.read_csv(seen_file, sep="\t", header=None).to_numpy()[:, :2].astype(np.int32)
left_out = pd.read_csv(left_out_file, sep="\t", header=None)
people, films = (int(n) + 1 for n in seen_all.max(0))
pair = left_out[0].str.strip("()").str.split(",", expand=True).astype(int).to_numpy()
# For each person, in this order: the film they rated last, and 99 they never rated.
to_rank = np.c_[pair[:, 1], left_out.iloc[:, 1:].to_numpy()].astype(np.int32)
films = max(films, int(to_rank.max()) + 1)

ever = np.zeros((people, films), bool)
ever[seen_all[:, 0], seen_all[:, 1]] = True
ever[np.arange(people), to_rank[:, 0]] = True


def held_back(rng):
    """One more film of each person, to choose settings by, with 99 others. Nobody learns from it."""
    order = rng.permutation(len(seen_all))
    _, first = np.unique(seen_all[order, 0], return_index=True)
    others = np.stack([rng.choice(np.flatnonzero(~row), 99, replace=False) for row in ever])
    mine = order[first]
    return mine, np.c_[seen_all[mine, 1], others].astype(np.int32)


mine, to_choose = held_back(np.random.default_rng(0))
seen = np.delete(seen_all, mine, axis=0)
# What the learning may know. Films "not rated" are drawn with this alone, as in the authors' code:
# to spare the film left out would give it away.
known = np.zeros_like(ever)
known[seen[:, 0], seen[:, 1]] = True
pd.DataFrame({"people": [people], "films": [films], "ratings to learn from": [len(seen)]})
```

**Output**

| people | films | ratings to learn from |
| --- | --- | --- |
| 6040 | 3706 | 988129 |

## How a list is judged

<sub>**kind** python</sub>

```python
# @name How a list is judged
def judge(scores):
    """Scores of shape (person, 100), the film left out first. Hits: how often it is in the first
    ten. Gain: the same, and worth more the higher it stands."""
    place = (scores[:, 1:] > scores[:, :1]).sum(1) + (scores[:, 1:] == scores[:, :1]).sum(1) // 2
    hit = place < 10
    return float(hit.mean()), float((hit / np.log2(place + 2)).mean())


def by_factors(mine, theirs, tilt, wanted):
    """Scores of some films for each person: a product of factors, and a number for each film."""
    return np.einsum("pf,pnf->pn", mine, theirs[wanted]) + tilt[wanted]


popular = np.bincount(seen[:, 1], minlength=films).astype(float)
results = {("popular films", 0): judge(popular[to_rank])}
pd.DataFrame([{"way": "popular films", "hits": results["popular films", 0][0]}])
```

**Output**

| way | hits |
| --- | --- |
| popular films | 0.4538 |

## What there was before

- **Popularity**: the same list for everybody.
- **BPR**: a multiplication that learns to put a film somebody saw before one they did not.
- **eALS**: a multiplication fitted to ones and zeros, with the zeros counting less.
- **Plain product**: a multiplication that learns "seen or not", as in the reply of 2020.

## The earlier ways: products of factors

<sub>**kind** python</sub>

```python
# @name The earlier ways: products of factors
# @timeout 3600

import numba as nb


@nb.njit(nogil=True)
def draw_unseen(person, known):
    while True:
        film = np.random.randint(known.shape[1])
        if not known[person, film]:
            return film


@nb.njit(nogil=True, fastmath=True)
def dot(a, b):
    total = np.float32(0)
    for k in range(len(a)):
        total += a[k] * b[k]
    return total


@nb.njit(nogil=True)
def start(seed, people, films, factors, spread):
    np.random.seed(seed)
    draw = lambda many: np.random.normal(0, spread, (many, factors)).astype(np.float32)
    return draw(people), draw(films)


@nb.njit(nogil=True, fastmath=True)
def one_pass(mine, theirs, lean, tilt, seen, known, size, hold, unseen):
    """Steps on one example at a time. With `unseen` films to each film seen, a yes-or-no loss on
    each of them. With none, BPR: the film seen has to score above one unseen."""
    size, hold = np.float32(size), np.float32(hold)
    for at in np.random.permutation(len(seen)):
        person, film = seen[at]
        p = mine[person]
        if unseen == 0:
            other = draw_unseen(person, known)
            a, b = theirs[film], theirs[other]
            lead = tilt[film] - tilt[other] + dot(p, a) - dot(p, b)
            push = np.float32(1 / (1 + np.exp(lead)))
            for k in range(len(p)):
                was = p[k]
                p[k] += size * (push * (a[k] - b[k]) - hold * was)
                a[k] += size * (push * was - hold * a[k])
                b[k] += size * (-push * was - hold * b[k])
            tilt[film] += size * (push - hold * tilt[film])
            tilt[other] += size * (-push - hold * tilt[other])
        for turn in range(unseen + 1 if unseen else 0):
            one = film if turn == 0 else np.random.randint(len(theirs))
            q = theirs[one]
            score = dot(p, q) + lean[person] + tilt[one] + tilt[-1]
            push = np.float32((turn == 0) - 1 / (1 + np.exp(-score)))
            for k in range(len(p)):
                was = p[k]
                p[k] += size * (push * q[k] - hold * was)
                q[k] += size * (push * was - hold * q[k])
            tilt[one] += size * (push - hold * tilt[one])
            lean[person] += size * (push - hold * lean[person])
            tilt[-1] += size * (push - hold * tilt[-1])


@nb.njit(nogil=True, fastmath=True)
def solve_side(mine, theirs, begins, others, weights_mine, weights_theirs, hold):
    """eALS: each factor in turn is set to what fits best, with every pair never seen counted as a
    no, in bulk. The more popular a film, the more a no to it counts."""
    factors = mine.shape[1]
    bulk = np.zeros((factors, factors), np.float32)
    for j in range(len(theirs)):
        for a in range(factors):
            by = weights_theirs[j] * theirs[j, a]
            for b in range(factors):
                bulk[a, b] += by * theirs[j, b]
    for i in range(len(mine)):
        near = others[begins[i] : begins[i + 1]]
        scores = np.empty(len(near), np.float32)
        for n, j in enumerate(near):
            scores[n] = dot(mine[i], theirs[j])
        for f in range(factors):
            top = below = np.float32(0)
            was = mine[i, f]
            for n, j in enumerate(near):
                q = theirs[j, f]
                less = 1 - weights_mine[i] * weights_theirs[j]
                top += (1 - less * (scores[n] - was * q)) * q
                below += less * q * q
            rest = dot(mine[i], bulk[f]) - was * bulk[f, f]
            top -= weights_mine[i] * rest
            below += weights_mine[i] * bulk[f, f] + hold
            mine[i, f] = top / below
            for n, j in enumerate(near):
                scores[n] += (mine[i, f] - was) * theirs[j, f]


def grouped(key, value, many):
    """The values of each key, one after the other, and where each key's begin."""
    order = np.argsort(key, kind="stable")
    return np.r_[0, np.cumsum(np.bincount(key, minlength=many))], value[order]


FROM_PEOPLE = grouped(seen[:, 0], seen[:, 1], people)
FROM_FILMS = grouped(seen[:, 1], seen[:, 0], films)


def best_of(passes, patience=5, every=1):
    """Goes on until the films held back have not been ranked better for a while. What counts is
    the pass that ranked those best."""
    best, waited = (-1.0, None, 0), 0
    for number, state in enumerate(passes, 1):
        if number % every:
            continue
        hits, gain = judge(by_factors(*state, to_choose))
        if hits + gain > best[0]:
            best, waited = (hits + gain, judge(by_factors(*state, to_rank)), number), 0
            kept = [x.copy() for x in state]
        elif (waited := waited + 1) >= patience:
            break
    return *best, kept


def steps(factors, size, hold, unseen, most, seed=0):
    mine, theirs = start(seed, people, films, factors, 0.1)
    lean, tilt = np.zeros(people, np.float32), np.zeros(films + 1, np.float32)
    for _ in range(most):
        one_pass(mine, theirs, lean, tilt, seen, known, size, hold, unseen)
        yield mine, theirs, tilt


def solved(factors, nos, tilted, hold, most, seed=0):
    mine, theirs = start(seed, people, films, factors, 0.01)
    weights = popular**tilted
    weights = (nos * weights / weights.sum()).astype(np.float32)
    flat = np.ones(people, np.float32)
    for _ in range(most):
        solve_side(mine, theirs, *FROM_PEOPLE, flat, weights, np.float32(hold))
        solve_side(theirs, mine, *FROM_FILMS, weights, flat, np.float32(hold))
        yield mine, theirs, np.zeros(films, np.float32)
```

## Settings for the earlier ways, chosen on films held back

<sub>**kind** python</sub>

```python
# @name Settings for the earlier ways, chosen on films held back
# @timeout 3600
from concurrent.futures import ThreadPoolExecutor


def bpr(factors, size, hold, most=100):
    return best_of(steps(factors, size, hold, 0, most), patience=4, every=2)


def eals(factors, nos, tilted, hold, most=100):
    return best_of(solved(factors, nos, tilted, hold, most), patience=4, every=2)


def product(factors, size, hold, unseen, most=256):
    return best_of(steps(factors, size, hold, unseen, most), patience=4, every=8)


TRIES = [
    *(("BPR", bpr, (size, hold)) for size in (0.01, 0.03, 0.1) for hold in (0.003, 0.01, 0.03)),
    *(
        ("eALS", eals, (nos, tilted, hold))
        for nos in (128, 256, 512)
        for tilted in (0.0, 0.4)
        for hold in (1, 3, 10)
    ),
    *(
        ("plain product", product, (size, hold, unseen))
        for size in (0.002, 0.005)
        for hold in (0.003, 0.005, 0.01)
        for unseen in (4, 8)
    ),
]
with ThreadPoolExecutor(4) as pool:
    scored = pool.map(lambda one: one[1](16, *one[2])[0], TRIES)
    tried = pd.DataFrame(
        [
            {"way": way, "settings": settings, "held back": s}
            for (way, _, settings), s in zip(TRIES, scored)
        ]
    )
tuned = tried.loc[tried.groupby("way")["held back"].idxmax()].set_index("way")["settings"].to_dict()
pd.DataFrame([{"way": way, "best settings": str(settings)} for way, settings in tuned.items()])
```

**Output**

| way | best settings |
| --- | --- |
| BPR | (0.01, 0.003) |
| eALS | (256, 0.4, 3) |
| plain product | (0.005, 0.003, 8) |

## The networks

- **GMF** multiplies as before, and then weighs the products.
- **MLP** puts the two lists side by side through layers that bend.
- **NeuMF** is both, added up at the end: either from scratch, or from a GMF and an MLP that were
  taught first.

## The networks

<sub>**kind** python</sub>

```python
# @name The networks
from functools import partial

import jax
import jax.numpy as jnp

BATCH = 1024


def widths(factors, layers):
    """Each layer is half as wide as the one before, and the last has as many units as factors."""
    return [factors * 2**n for n in range(layers)][::-1]


def begin(key, factors, product=True, layers=None):
    """The parts of a network. `product` is the half that multiplies factors, `layers` how many
    layers the other half has, if there is one."""
    keys = iter(jax.random.split(key, 20))
    small = lambda *shape: 0.01 * jax.random.normal(next(keys), shape)
    net = {"out": jnp.zeros((0,)), "shift": jnp.zeros(())}
    ins = 0
    if product:
        net["p"], net["q"] = small(people, factors), small(films, factors)
        ins += factors
    if layers is not None:
        net["person"], net["film"] = small(people, 2 * factors), small(films, 2 * factors)
        sizes = [4 * factors, *widths(factors, layers)]
        glorot = jax.nn.initializers.glorot_uniform()
        net["layers"] = [
            (glorot(next(keys), (a, b)), jnp.zeros(b))
            for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        ]
        ins += sizes[-1]
    reach = (3 / ins) ** 0.5
    net["out"] = jax.random.uniform(next(keys), (ins,), minval=-reach, maxval=reach)
    return net


def score(net, person, film, bend=jax.nn.relu):
    """How much a person should like a film, before it is squeezed into a share."""
    parts = []
    if "p" in net:
        parts.append(net["p"][person] * net["q"][film])
    if "layers" in net:
        x = jnp.concatenate([net["person"][person], net["film"][film]], -1)
        for weights, shift in net["layers"]:
            x = bend(x @ weights + shift)
        parts.append(x)
    return jnp.concatenate(parts, -1) @ net["out"] + net["shift"]


def no_bend(x):
    return x


@nb.njit
def examples(seed, seen, known, unseen):
    """Every rating, and with each so many films the person never rated, in a random order."""
    np.random.seed(seed)
    many = len(seen) * (unseen + 1)
    who, what = np.empty(many, np.int32), np.empty(many, np.int32)
    liked = np.zeros(many, np.float32)
    for place, number in enumerate(np.random.permutation(many)):
        person, film = seen[number % len(seen)]
        who[place], what[place] = person, film
        liked[place] = number < len(seen)
        if number >= len(seen):
            what[place] = draw_unseen(person, known)
    return who, what, liked


@partial(jax.jit, static_argnames=("bend", "adam"))
def one_round(net, memory, batches, size, bend=jax.nn.relu, adam=True):
    """Once through the examples, batch by batch, by Adam or by plain steps."""

    def loss(net, who, what, liked):
        x = score(net, who, what, bend)
        return (jax.nn.softplus(x) - liked * x).mean()

    def one(state, some):
        net, mean, square, t = state
        slope = jax.grad(loss)(net, *some)
        if not adam:
            return (jax.tree.map(lambda w, g: w - size * g, net, slope), mean, square, t), None
        mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
        square = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, square, slope)
        now = size * jnp.sqrt(1 - 0.999 ** (t + 1)) / (1 - 0.9 ** (t + 1))
        net = jax.tree.map(lambda w, m, v: w - now * m / (jnp.sqrt(v) + 1e-8), net, mean, square)
        return (net, mean, square, t + 1), None

    (net, *memory), _ = jax.lax.scan(one, (net, *memory), batches)
    return net, memory


@partial(jax.jit, static_argnames=("bend",))
def ranks(net, wanted, bend=jax.nn.relu):
    everyone = jnp.broadcast_to(jnp.arange(people)[:, None], wanted.shape)
    return score(net, everyone, wanted, bend)


def taught(net, size, most=20, patience=4, seed=0, unseen=4, **how):
    """Goes on until the films held back have not been ranked better for a while, and keeps the
    network that ranked those best."""
    still = jax.tree.map(jnp.zeros_like, net)
    memory = [still, still, 0.0]
    bend = how.get("bend", jax.nn.relu)
    best, waited = (sum(judge(np.asarray(ranks(net, to_choose, bend)))), 0, net), 0
    for number in range(1, most + 1):
        parts = examples(1000 * seed + number, seen, known, unseen)
        batches = [x[: len(x) // BATCH * BATCH].reshape(-1, BATCH) for x in parts]
        net, memory = one_round(net, memory, batches, size, **how)
        now = sum(judge(np.asarray(ranks(net, to_choose, bend))))
        if now > best[0]:
            best, waited = (now, number, net), 0
        elif (waited := waited + 1) >= patience:
            break
    return best[2], best[1], judge(np.asarray(ranks(best[2], to_rank, bend)))


def joined(product, layered, share=0.5):
    """One network out of the two halves, each of them already taught."""
    net = {**layered, "p": product["p"], "q": product["q"]}
    net["out"] = jnp.concatenate([share * product["out"], (1 - share) * layered["out"]])
    net["shift"] = share * product["shift"] + (1 - share) * layered["shift"]
    return net
```

## Seven ways at four sizes

<sub>**kind** python</sub>

```python
# @name Seven ways at four sizes
# @timeout 10800
FACTORS = (8, 16, 32, 64)
WAYS = {"BPR": bpr, "eALS": eals, "plain product": product}
ways_judged, products, passes_taken = {}, {}, {}
jobs = [(way, factors) for factors in FACTORS for way in WAYS] + [
    ("plain product", 3 * factors) for factors in FACTORS
]
with ThreadPoolExecutor(4) as pool:
    for job, (_, judged_, number, kept) in zip(
        jobs, pool.map(lambda job: WAYS[job[0]](job[1], *tuned[job[0]]), jobs), strict=True
    ):
        ways_judged[job], products[job], passes_taken[job] = judged_, kept, number

networks = {}
for factors in FACTORS:
    keys = jax.random.split(jax.random.key(factors), 3)
    kinds = {"GMF": (True, None), "MLP": (False, 3), "NeuMF from scratch": (True, 3)}
    for key, (way, parts) in zip(keys, kinds.items(), strict=True):
        net, number, judged_ = taught(begin(key, factors, *parts), 0.001)
        networks[way, factors], passes_taken[way, factors] = net, number
        ways_judged[way, factors] = judged_
    halves = joined(networks["GMF", factors], networks["MLP", factors])
    net, number, judged_ = taught(halves, 0.01, most=10, adam=False)
    networks["NeuMF", factors], passes_taken["NeuMF", factors] = net, number
    ways_judged["NeuMF", factors] = judged_
by_size = pd.DataFrame(
    [
        {"way": way, "factors": f, "hits": hits, "gain": gain}
        for (way, f), (hits, gain) in ways_judged.items()
    ]
)
by_size.pivot_table(index="way", columns="factors", values="hits").round(3).reset_index()
```

**Output**

| way | 8 | 16 | 24 | 32 | 48 | 64 | 96 | 192 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BPR | 0.639 | 0.681 |  | 0.691 |  | 0.695 |  |  |
| GMF | 0.634 | 0.688 |  | 0.689 |  | 0.704 |  |  |
| MLP | 0.658 | 0.679 |  | 0.682 |  | 0.685 |  |  |
| NeuMF | 0.669 | 0.698 |  | 0.708 |  | 0.715 |  |  |
| NeuMF from scratch | 0.678 | 0.691 |  | 0.693 |  | 0.692 |  |  |
| eALS | 0.629 | 0.669 |  | 0.704 |  | 0.701 |  |  |
| plain product | 0.651 | 0.688 | 0.711 | 0.717 | 0.721 | 0.72 | 0.718 | 0.722 |

## What matters in it

## How many layers, and do they have to bend?

<sub>**kind** python</sub>

```python
# @name How many layers, and do they have to bend?
# @timeout 7200
layer_rows = []
for factors in (16, 32):
    for layers in range(5):
        for bend in (jax.nn.relu, no_bend) if layers == 3 else (jax.nn.relu,):
            if layers == 3 and bend is jax.nn.relu:
                judged_ = ways_judged["MLP", factors]
            else:
                net = begin(jax.random.key(layers), factors, False, layers)
                *_, judged_ = taught(net, 0.001, bend=bend)
            layer_rows.append(
                {
                    "factors": factors,
                    "layers": layers,
                    "bends": bend is jax.nn.relu,
                    "hits": judged_[0],
                    "gain": judged_[1],
                }
            )
layer_table = pd.DataFrame(layer_rows)
layer_table.pivot_table(index=["layers", "bends"], columns="factors", values="hits").round(
    3
).reset_index()
```

**Output**

| layers | bends | 16 | 32 |
| --- | --- | --- | --- |
| 0 | True | 0.451 | 0.452 |
| 1 | True | 0.646 | 0.665 |
| 2 | True | 0.661 | 0.672 |
| 3 | False | 0.451 | 0.452 |
| 3 | True | 0.679 | 0.682 |
| 4 | True | 0.678 | 0.691 |

## How many films unseen to each film seen?

<sub>**kind** python</sub>

```python
# @name How many films unseen to each film seen?
# @timeout 7200
unseen_rows = []
for unseen in (1, 2, 4, 6, 8):
    halves = [
        taught(begin(key, 16, *parts), 0.001, unseen=unseen)[0]
        for key, parts in zip(jax.random.split(jax.random.key(16), 2), ((True, None), (False, 3)))
    ]
    *_, judged_ = taught(joined(*halves), 0.01, most=10, adam=False, unseen=unseen)
    unseen_rows.append({"unseen": unseen, "hits": judged_[0], "gain": judged_[1]})
unseen_table = pd.DataFrame(unseen_rows)
unseen_table.round(3)
```

**Output**

| unseen | hits | gain |
| --- | --- | --- |
| 1 | 0.66 | 0.383 |
| 2 | 0.683 | 0.405 |
| 4 | 0.698 | 0.417 |
| 6 | 0.702 | 0.422 |
| 8 | 0.694 | 0.417 |

## Ranked among all films

Nobody is ever shown 100 films drawn by chance. Krichene and Rendle
([2020](https://doi.org/10.1145/3394486.3403226)) showed that such a small list can change which
method wins. So the same networks rank all the films a person has not rated.

## Ranked among all films

<sub>**kind** python</sub>

```python
# @name Ranked among all films
# @timeout 3600
def among_all(way, factors):
    """Hits and gain when the film left out is ranked among every film the person never rated."""
    everyone, every = np.arange(people)[:, None], np.arange(films)
    if (way, factors) in products:
        mine, theirs, tilt = products[way, factors]
        scores = mine @ theirs.T + tilt[every]
    else:
        net = networks[way, factors]
        scores = np.concatenate(
            [
                score(net, *(jnp.asarray(x) for x in np.broadcast_arrays(some, every)))
                for some in np.array_split(everyone, 20)
            ]
        )
    own = np.take_along_axis(scores, to_rank[:, :1], 1)
    place = ((scores > own) & ~ever).sum(1) + ((scores == own) & ~ever).sum(1) // 2
    hit = place < 10
    return float(hit.mean()), float((hit / np.log2(place + 2)).mean())


all_rows = [
    {"way": way, "factors": factors, "hits": hits, "gain": gain}
    for way, factors in by_size[["way", "factors"]].itertuples(index=False)
    for hits, gain in [among_all(way, factors)]
]
among_table = pd.DataFrame(all_rows)
among_table.pivot_table(index="way", columns="factors", values="hits").round(3).reset_index()
```

**Output**

| way | 8 | 16 | 24 | 32 | 48 | 64 | 96 | 192 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BPR | 0.067 | 0.075 |  | 0.079 |  | 0.079 |  |  |
| GMF | 0.071 | 0.078 |  | 0.086 |  | 0.083 |  |  |
| MLP | 0.074 | 0.079 |  | 0.083 |  | 0.083 |  |  |
| NeuMF | 0.076 | 0.086 |  | 0.089 |  | 0.09 |  |  |
| NeuMF from scratch | 0.079 | 0.088 |  | 0.081 |  | 0.078 |  |  |
| eALS | 0.069 | 0.074 |  | 0.086 |  | 0.095 |  |  |
| plain product | 0.068 | 0.079 | 0.087 | 0.091 | 0.094 | 0.095 | 0.091 | 0.096 |

## Side by side

<sub>**kind** python</sub>

```python
# @name Side by side
import matplotlib.pyplot as plt

WAY_LOOKS = {
    "NeuMF": ("#3b82f6", "o-"),
    "GMF": ("#0f766e", "o-"),
    "MLP": ("#6d28d9", "o-"),
    "plain product": ("#c2410c", "s--"),
    "eALS": ("#a16207", "s--"),
    "BPR": ("#78716c", "s--"),
}


def draw_ways():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for axis, table, title in (
        (axes[0], by_size, "The film left out is in the first ten of 100"),
        (axes[1], among_table, "In the first ten of all films"),
    ):
        wide = table[table["factors"].isin(FACTORS)].pivot_table(
            index="factors", columns="way", values="hits"
        )
        for way, (color, style) in WAY_LOOKS.items():
            axis.plot(wide.index.astype(str), wide[way], style, color=color, label=way)
        axis.set(title=title, xlabel="factors", ylabel="share of people")
    axes[0].legend(ncols=2)
    return fig


draw_ways()
```

![cell output](results/1.png)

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


hits = by_size.pivot_table(index="way", columns="factors", values="hits")
by_layer = layer_table.set_index(["factors", "layers", "bends"])["hits"]
by_fame = results["popular films", 0][0]
four = [[by_layer[f, n, True] for n in range(1, 5)] for f in (16, 32)]
many_unseen = unseen_table.set_index("unseen")["hits"]
favorite = int(many_unseen.idxmax())


def at_each(way):
    return ", ".join(f"{hits.loc[way, f]:.3f}" for f in FACTORS)


claims = pd.DataFrame(
    [
        (
            "The joined network beats the best earlier methods",
            "hits with 8, 16, 32, 64 factors: "
            + "; ".join(f"{way} {at_each(way)}" for way in ("NeuMF", "eALS", "BPR")),
            word(
                hits.loc["NeuMF", f] >= hits.loc[way, f] + 0.01
                for f in FACTORS
                for way in ("BPR", "eALS")
            ),
        ),
        (
            "Its simpler half already beats BPR, the same model with another loss",
            f"GMF {at_each('GMF')}; BPR {at_each('BPR')}",
            word(hits.loc["GMF", f] > hits.loc["BPR", f] for f in FACTORS),
        ),
        (
            "Starting it from its two halves, learned first, helps",
            f"from the halves {at_each('NeuMF')}; from scratch {at_each('NeuMF from scratch')}",
            word([sum(hits.loc["NeuMF"] > hits.loc["NeuMF from scratch"]) >= 3]),
        ),
        (
            "More layers help",
            "hits with one to four layers: "
            + "; ".join(
                ", ".join(f"{h:.3f}" for h in some) + f" ({f} factors)"
                for f, some in zip((16, 32), four, strict=True)
            ),
            word(
                all(a < b for a, b in zip(some[:-1], some[1:])) and some[-1] - some[0] >= 0.005
                for some in four
            ),
        ),
        (
            "Without a layer between, person and film joined learn nothing beyond popularity",
            f"hits {by_layer[16, 0, True]:.3f} and {by_layer[32, 0, True]:.3f}, popularity {by_fame:.3f}",
            word(abs(by_layer[f, 0, True] - by_fame) <= 0.01 for f in (16, 32)),
        ),
        (
            "The layers have to bend",
            "three layers, bent and straight: "
            + "; ".join(
                f"{by_layer[f, 3, True]:.3f} and {by_layer[f, 3, False]:.3f} ({f} factors)"
                for f in (16, 32)
            ),
            word(by_layer[f, 3, False] <= by_layer[f, 3, True] - 0.05 for f in (16, 32)),
        ),
        (
            "Three to six films not seen for each one seen is best, one is too few",
            "hits: " + ", ".join(f"{h:.3f} ({n})" for n, h in many_unseen.items()),
            word([3 <= favorite <= 6, many_unseen[favorite] >= many_unseen[1] + 0.005]),
        ),
        ("All this holds for Pinterest too", "left out, for its time", "not tested"),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| The joined network beats the best earlier methods | hits with 8, 16, 32, 64 factors: NeuMF 0.669, 0.698, 0.708, 0.715; eALS 0.629, 0.669, 0.704, 0.701; BPR 0.639, 0.681, 0.691, 0.695 | in part |
| Its simpler half already beats BPR, the same model with another loss | GMF 0.634, 0.688, 0.689, 0.704; BPR 0.639, 0.681, 0.691, 0.695 | in part |
| Starting it from its two halves, learned first, helps | from the halves 0.669, 0.698, 0.708, 0.715; from scratch 0.678, 0.691, 0.693, 0.692 | holds |
| More layers help | hits with one to four layers: 0.646, 0.661, 0.679, 0.678 (16 factors); 0.665, 0.672, 0.682, 0.691 (32 factors) | in part |
| Without a layer between, person and film joined learn nothing beyond popularity | hits 0.451 and 0.452, popularity 0.454 | holds |
| The layers have to bend | three layers, bent and straight: 0.679 and 0.451 (16 factors); 0.682 and 0.452 (32 factors) | holds |
| Three to six films not seen for each one seen is best, one is too few | hits: 0.660 (1), 0.683 (2), 0.698 (4), 0.702 (6), 0.694 (8) | holds |
| All this holds for Pinterest too | left out, for its time | not tested |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **The film held back** to choose settings by is never learned from, not even for the last result.
  The paper does not say what it did.
- **Batches of 1,024** and steps of 0.001 for all networks, both within what the paper tried.
- **One start for each network.** Another start moves the hits by about 0.003.
- **Films only.** Pinterest, the paper's second set, is left out for its time.

A cell that says *not tested* is one where there was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
WHERE = (
    "abstract; section 4.2; figure 4; table 2",
    "section 4.2; figure 4",
    "section 4.2; table 2",
    "abstract; section 4.4; table 3",
    "section 4.4; table 3",
    "section 4.4",
    "section 4.3; figure 7",
    "section 4; figure 4",
)
full = among_table.pivot_table(index="way", columns="factors", values="hits")


def among_each(way):
    return ", ".join(f"{full.loc[way, f]:.3f}" for f in FACTORS)


rivals = {f: hits.loc["plain product", 3 * f] for f in FACTORS}
MORE = [
    (
        "next to a plain product with as many numbers a person, so three times the factors, its "
        f"settings chosen on the films held back: NeuMF {at_each('NeuMF')}, product "
        + ", ".join(f"{rivals[f]:.3f}" for f in FACTORS),
        word(hits.loc["NeuMF", f] >= rivals[f] + 0.005 for f in FACTORS),
    ),
    (
        "and when the film is ranked among all films, not 100? "
        + "; ".join(f"{way} {among_each(way)}" for way in ("GMF", "BPR")),
        word(full.loc["GMF", f] > full.loc["BPR", f] for f in FACTORS),
    ),
    (
        "and when the film is ranked among all films, not 100? from the halves "
        f"{among_each('NeuMF')}; from scratch {among_each('NeuMF from scratch')}",
        word([sum(full.loc["NeuMF"] > full.loc["NeuMF from scratch"]) >= 3]),
    ),
]
BEYOND = dict(enumerate(MORE))
NOTHING = ("", "not tested")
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
| The joined network beats the best earlier methods | abstract; section 4.2; figure 4; table 2 | hits with 8, 16, 32, 64 factors: NeuMF 0.669, 0.698, 0.708, 0.715; eALS 0.629, 0.669, 0.704, 0.701; BPR 0.639, 0.681, 0.691, 0.695 | in part | next to a plain product with as many numbers a person, so three times the factors, its settings chosen on the films held back: NeuMF 0.669, 0.698, 0.708, 0.715, product 0.711, 0.721, 0.718, 0.722 | does not hold |
| Its simpler half already beats BPR, the same model with another loss | section 4.2; figure 4 | GMF 0.634, 0.688, 0.689, 0.704; BPR 0.639, 0.681, 0.691, 0.695 | in part | and when the film is ranked among all films, not 100? GMF 0.071, 0.078, 0.086, 0.083; BPR 0.067, 0.075, 0.079, 0.079 | holds |
| Starting it from its two halves, learned first, helps | section 4.2; table 2 | from the halves 0.669, 0.698, 0.708, 0.715; from scratch 0.678, 0.691, 0.693, 0.692 | holds | and when the film is ranked among all films, not 100? from the halves 0.076, 0.086, 0.089, 0.090; from scratch 0.079, 0.088, 0.081, 0.078 | does not hold |
| More layers help | abstract; section 4.4; table 3 | hits with one to four layers: 0.646, 0.661, 0.679, 0.678 (16 factors); 0.665, 0.672, 0.682, 0.691 (32 factors) | in part |  | not tested |
| Without a layer between, person and film joined learn nothing beyond popularity | section 4.4; table 3 | hits 0.451 and 0.452, popularity 0.454 | holds |  | not tested |
| The layers have to bend | section 4.4 | three layers, bent and straight: 0.679 and 0.451 (16 factors); 0.682 and 0.452 (32 factors) | holds |  | not tested |
| Three to six films not seen for each one seen is best, one is too few | section 4.3; figure 7 | hits: 0.660 (1), 0.683 (2), 0.698 (4), 0.702 (6), 0.694 (8) | holds |  | not tested |
| All this holds for Pinterest too | section 4; figure 4 | left out, for its time | not tested |  | not tested |

## Use it

- **Tune the plain multiplication first.** Lists of numbers, a push toward small ones, several
  wrong films for each right one. It is hard to beat and quick to ask.
- **Rank all films**, not the right one among 100 others, when you compare two ways.
  [Krichene and Rendle, 2020](https://doi.org/10.1145/3394486.3403226) show why.
- **The other side.** [Rendle and others, 2020](https://arxiv.org/abs/2005.09683), with far bigger
  tuning than here.
- **Ready-made.** The authors' [code](https://github.com/hexiangnan/neural_collaborative_filtering),
  with the split used here.
- **Cite the paper** for the idea: He and others, *Neural Collaborative Filtering*, WWW 2017. Cite
  this notebook for the check.

*Data: MovieLens 1M, of GroupLens, as split by the paper's authors.*
