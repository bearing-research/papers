# Auto-Encoding Variational Bayes, rebuilt

Diederik Kingma and Max Welling, ICLR 2014
([paper](https://arxiv.org/abs/1312.6114)).

Suppose every picture of a digit comes from a few hidden numbers that nobody wrote down. Can a
computer learn both to guess those numbers from a picture and to draw a picture from them?
*Auto-Encoding Variational Bayes* showed how to teach the two at once, with ordinary slopes. The
result is known as the variational autoencoder. Rezende, Mohamed and Wierstra
([2014](https://arxiv.org/abs/1401.4082)) found the same at about the same time.

This notebook writes the method out in JAX, next to the two older ways that the paper compares it
with, and lets all of them learn from the same digits.

**What came out**

- It beats *wake and sleep*, the older way to teach such a pair, with 3, 5, 10, 20 and 200 hidden
  numbers. After 10 million digits it is 8 to 14 nats ahead on new digits with up to 20, and 41
  with 200. It is ahead at every look after the first million, and on clothes too.
- With hidden numbers to spare it does not learn by heart, as the paper says. Given 200, it puts 61
  to use. But the spare ones are not free: on new digits 200 is still 4 nats behind 20.
- With only 1,000 digits it does learn them by heart. New ones get worse after about half a million
  seen with 20 hidden numbers, and after 2 million with 200. At its best 20 is ahead by 2.4 nats.
  If nobody stops them in time, 200 does far less harm.
- One random draw for each digit is nearly as good as ten. Ten stays ahead, by less than a nat.
- The older slope, which needs only a score, has at least 12,000 times the variance. A common way
  to calm it brings that down to between 480 and 1,120 times.
- New digits are more likely under its model than after wake and sleep, and than after *Monte Carlo
  EM*. With 50,000 to learn from, Monte Carlo EM starts 21 nats behind and is catching up: 3 are
  left at the end, where the paper's own runs go on for longer.

Not tested: the paper's pictures of a face, in greys. The place that keeps them could not be
reached.

Press **Run All**. The first run downloads 42 MB. The rest takes about an hour on four cores, and
up to 5 GB of memory.

## Read the digits

<sub>**kind** python</sub>

```python
# @name Read the digits
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip

import numpy as np
import pandas as pd


def pictures(path, seed):
    """Every pixel is ink or no ink, drawn once with its grey as the chance of ink. So the model
    gives a true probability to exactly what it sees."""
    grey = np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=16).reshape(-1, 784)
    drawn = np.random.default_rng(seed).random(grey.shape, np.float32) * 255 < grey
    return drawn.astype(np.float32)


def kinds(path):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=8).astype(int)


# The paper learns from 50,000 and does not use the answers. They only color a figure.
learn_x, new_x = pictures(digits_train, 0)[:50000], pictures(digits_test, 1)
new_kind = kinds(digits_test_labels)
pd.DataFrame({"digits": ["to learn from", "new"], "pictures": [len(learn_x), len(new_x)]})
```

**Output**

| digits | pictures |
| --- | --- |
| to learn from | 50000 |
| new | 10000 |

## A picture from a few hidden numbers

Suppose every picture of a digit was drawn from a handful of hidden numbers: how slanted, how
thick, which digit. A *decoder* turns such numbers, $z$, into a picture $x$. To teach it you would
need to know which $z$ each picture came from, and nobody does. Working it out exactly means going
over every possible $z$.

The paper lets a second network guess. This *encoder* looks at a picture and says where its $z$
probably lies: a middle and a spread for each hidden number. Then both learn at once, by going up on

$$\mathcal{L}(x) = \mathbb{E}_{z \sim q(z|x)}\big[\log p(x|z)\big] - D_{KL}\big(q(z|x)\,\|\,p(z)\big)
\le \log p(x)$$

The first part asks that the picture can be drawn again from the guess. The second asks that the
guesses stay close to a standard normal, so that numbers drawn from one give good pictures. The
whole is never above the true log probability of the picture, so it is called a lower bound.

One thing stood in the way. The guess is drawn at random, and there is no slope through a draw. The
paper writes the draw as $z = \text{middle} + \text{spread} \cdot \epsilon$, with the randomness
kept apart in $\epsilon$. Now there is one. [Rezende and others](https://arxiv.org/abs/1401.4082)
found the same at the same time.

## The model, and two ways to learn it

<sub>**kind** python</sub>

```python
# @name The model, and two ways to learn it
import jax
import jax.numpy as jnp

BATCH = 100


def first_weights(key, latent, hidden=500, pixels=784):
    """An encoder from pixels to a mean and a spread for each latent variable, and a decoder back.
    The paper draws every weight from a normal distribution with variance 0.01."""
    shapes = {
        "read": (pixels, hidden),
        "mean": (hidden, latent),
        "spread": (hidden, latent),
        "draw": (latent, hidden),
        "pixel": (hidden, pixels),
    }
    keys = jax.random.split(key, len(shapes))
    return {
        name: (0.1 * jax.random.normal(k, shape), jnp.zeros(shape[1]))
        for k, (name, shape) in zip(keys, shapes.items(), strict=True)
    }


def layer(weights, name, x):
    times, plus = weights[name]
    return x @ times + plus


def encode(weights, x):
    """The mean and the log variance of the latent variables, given a picture."""
    seen = jnp.tanh(layer(weights, "read", x))
    return layer(weights, "mean", seen), layer(weights, "spread", seen)


def log_picture(weights, x, z):
    """log p(x | z): how likely the decoder finds this picture."""
    score = layer(weights, "pixel", jnp.tanh(layer(weights, "draw", z)))
    return (x * score - jax.nn.softplus(score)).sum(axis=-1)


def log_normal(z, mean=0.0, spread=0.0):
    """The log density of a normal distribution. `spread` is the log of its variance."""
    each = jnp.log(2 * jnp.pi) + spread + (z - mean) ** 2 * jnp.exp(-spread)
    return -0.5 * each.sum(axis=-1)


def distance(mean, spread):
    """The KL divergence between the encoder's guess and a standard normal, worked out by hand."""
    return 0.5 * (jnp.exp(spread) + mean**2 - 1 - spread).sum(axis=-1)


def bound(weights, x, key, draws=1):
    """The paper's lower bound on log p(x). The latent variables are drawn as mean + noise times
    spread, so that the slope can pass through the draw."""
    mean, spread = encode(weights, x)
    noise = jax.random.normal(key, (draws, *mean.shape))
    return log_picture(weights, x, mean + jnp.exp(spread / 2) * noise).mean(axis=0) - distance(
        mean, spread
    )


def by_bound(weights, x, key):
    """What the paper's method goes down on."""
    return -bound(weights, x, key).mean()


def by_wake_and_sleep(weights, x, key):
    """Wake: guess the latent variables of a real picture, and teach the decoder to draw it.
    Sleep: let the decoder dream up a picture, and teach the encoder what it was dreamt from."""
    one, two, three = jax.random.split(key, 3)
    mean, spread = encode(weights, x)
    z = jax.lax.stop_gradient(mean + jnp.exp(spread / 2) * jax.random.normal(one, mean.shape))
    wake = log_picture(weights, x, z)
    dream = jax.random.normal(two, mean.shape)
    chance = jax.nn.sigmoid(layer(weights, "pixel", jnp.tanh(layer(weights, "draw", dream))))
    picture = jax.lax.stop_gradient(jax.random.bernoulli(three, chance).astype(x.dtype))
    sleep = log_normal(dream, *encode(weights, picture))
    return -(wake + sleep).mean()
```

## Learn, and look at the bound on the way

<sub>**kind** python</sub>

```python
# @name Learn, and look at the bound on the way
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from queue import SimpleQueue


@partial(jax.jit, static_argnames=("loss", "steps", "watch"))
def stretch(loss, steps, watch, size, x, new, state, key):
    """Some steps of Adagrad on batches of 100, as in the paper, and then a look at the bound on
    pictures learned from and on new ones."""

    def step(state, key):
        weights, squares = state
        which, noise = jax.random.split(key)
        some = x[jax.random.randint(which, (BATCH,), 0, len(x))]
        slope = jax.grad(loss)(weights, some, noise)
        # The paper's weak pull of every weight to zero, a standard normal prior.
        slope = jax.tree.map(lambda s, w: s + w / len(x), slope, weights)
        squares = jax.tree.map(lambda q, s: q + s**2, squares, slope)
        move = jax.tree.map(lambda s, q: size * s / (jnp.sqrt(q) + 1e-8), slope, squares)
        return (jax.tree.map(jnp.subtract, weights, move), squares), None

    on, look = jax.random.split(key)
    state, _ = jax.lax.scan(step, state, jax.random.split(on, steps))
    return state, [bound(state[0], some[:watch], look, 5).mean() for some in (x, new)]


def learn(loss, x, new, latent, millions, size, hidden=500, looks=20, seed=0, watch=5000):
    """Learn from `x`, and watch `new`. Gives the weights at each of `looks` looks on the way, and
    the bound on both."""
    x, new = jnp.asarray(x), jnp.asarray(new)
    steps = round(millions * 1e6 / BATCH / looks)
    one, two = jax.random.split(jax.random.PRNGKey(seed))
    weights = first_weights(one, latent, hidden, x.shape[1])
    state, on_the_way, path = (weights, jax.tree.map(jnp.zeros_like, weights)), [], []
    for n, key in enumerate(jax.random.split(two, looks)):
        state, (known, unknown) = stretch(loss, steps, watch, size, x, new, state, key)
        on_the_way.append(jax.tree.map(np.asarray, state[0]))
        seen = {"learned from": float(known), "new": float(unknown)}
        path.append({"millions": millions * (n + 1) / looks} | seen)
    return on_the_way, pd.DataFrame(path)


def side_by_side(job, *lists):
    """Run a job for each item, one on each of the four devices that `notebook.toml` asks JAX for.
    Networks this small gain little from sharing one job among all processors."""
    free = SimpleQueue()
    for device in jax.devices():
        free.put(device)

    def run(*items):
        device = free.get()
        try:
            with jax.default_device(device):
                return job(*items)
        finally:
            free.put(device)

    with ThreadPoolExecutor(len(jax.devices())) as pool:
        return list(pool.map(run, *lists))
```

## Against wake and sleep

The older way to teach such a pair of networks is *wake and sleep* (Hinton and others, 1995).
Awake, the encoder guesses, and the decoder learns to draw the picture from that. Asleep, the
decoder dreams up a picture, and the encoder learns what it was dreamt from. Each has its own aim,
and together they do not go up on any one thing.

Both learn here from the same 50,000 digits, with the same networks and the paper's settings: 500
hidden units, batches of 100, Adagrad with the best of three step sizes. The paper goes on to 100
million digits seen, and this notebook stops at 10 million. All the numbers are nats per digit, and
higher is better.

## Five sizes, two ways to learn

<sub>**kind** python</sub>

```python
# @name Five sizes, two ways to learn
# @timeout 7200
MILLIONS = 10
WAYS = {"the paper's way": by_bound, "wake and sleep": by_wake_and_sleep}
SIZES = (0.01, 0.02, 0.1)  # the paper's three step sizes for Adagrad


def best_size(loss, x, latent, **settings):
    """As in the paper, the step size that does best early on, on the digits learned from."""
    early = {size: learn(loss, x, x, latent, 0.1, size, looks=1, **settings)[1] for size in SIZES}
    return max(SIZES, key=lambda size: early[size]["learned from"].iloc[-1])


def one_model(latent, way):
    size = best_size(WAYS[way], learn_x, latent)
    on_the_way, path = learn(WAYS[way], learn_x, new_x, latent, MILLIONS, size)
    return on_the_way[-1], path.assign(latent=latent, way=way, size=size)


asked = [(latent, way) for latent in (200, 20, 10, 5, 3) for way in WAYS]
learned = side_by_side(one_model, *zip(*asked, strict=True))
models = {what: weights for what, (weights, _) in zip(asked, learned, strict=True)}
bounds = pd.concat([path for _, path in learned], ignore_index=True)
last = bounds[np.isclose(bounds["millions"], MILLIONS)]
last = last[["latent", "way", "size", "learned from", "new"]].sort_values(["latent", "way"])
last.reset_index(drop=True).round({"learned from": 1, "new": 1})
```

**Output**

| latent | way | size | learned from | new |
| --- | --- | --- | --- | --- |
| 3 | the paper's way | 0.01 | -139.7 | -142.6 |
| 3 | wake and sleep | 0.01 | -152.4 | -151.9 |
| 5 | the paper's way | 0.02 | -120.2 | -124.7 |
| 5 | wake and sleep | 0.01 | -131.5 | -133.2 |
| 10 | the paper's way | 0.02 | -104.2 | -107.6 |
| 10 | wake and sleep | 0.01 | -115.1 | -115.4 |
| 20 | the paper's way | 0.02 | -99.5 | -101.5 |
| 20 | wake and sleep | 0.01 | -115.4 | -116 |
| 200 | the paper's way | 0.01 | -105 | -105.8 |
| 200 | wake and sleep | 0.01 | -147.4 | -146.8 |

## The bound while learning

<sub>**kind** python</sub>

```python
# @name The bound while learning
import matplotlib.pyplot as plt

plt.style.use("strata")
COLORS = {"the paper's way": "C0", "wake and sleep": "C1", "Monte Carlo EM": "C2"}


def draw_bounds(rows):
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6), sharey=True)
    for ax, (latent, some) in zip(axes, rows.groupby("latent"), strict=True):
        for way, path in some.groupby("way"):
            ax.plot(path["millions"], path["new"], color=COLORS[way], label=way)
            ax.plot(path["millions"], path["learned from"], color=COLORS[way], ls=":", lw=1.2)
        ax.set_title(f"{latent} latent")
        ax.set_xlabel("millions of digits seen")
    axes.flat[0].set_ylim(-170, -95)
    axes.flat[0].set_ylabel("bound (dotted: learned from)")
    axes.flat[4].legend(loc="center right")
    fig.tight_layout()
    return fig


draw_bounds(bounds)
```

![cell output](results/1.png)

### Can it learn too well?

A model with more hidden numbers than it needs might be expected to learn its own digits by heart.
The paper says that more of them do not make this worse, since the second part of the bound holds
them back. The first table shows how: a hidden number that does not earn its place is left alone.
That was found again and studied later, by [Burda and others](https://arxiv.org/abs/1509.00519) and
[Bowman and others](https://arxiv.org/abs/1511.06349).

It is easy not to learn 50,000 digits by heart. The second table gives the model 1,000.

## How many latent variables are put to use?

<sub>**kind** python</sub>

```python
# @name How many latent variables are put to use?
def used(weights, x, least=0.01):
    """A latent variable whose guess hardly leaves the standard normal says nothing about the
    picture. This counts the others, and the nats they hold per picture."""
    mean, spread = encode(weights, jnp.asarray(x))
    each = 0.5 * (jnp.exp(spread) + mean**2 - 1 - spread).mean(axis=0)
    return {"in use": int((each > least).sum()), "nats held": round(float(each.sum()), 1)}


pd.DataFrame(
    [
        {"latent": latent} | used(weights, new_x)
        for (latent, way), weights in sorted(models.items())
        if way == "the paper's way"
    ]
)
```

**Output**

| latent | in use | nats held |
| --- | --- | --- |
| 3 | 3 | 7.7 |
| 5 | 5 | 11.6 |
| 10 | 10 | 18.8 |
| 20 | 20 | 27.2 |
| 200 | 61 | 32.5 |

## Only a thousand digits to learn from

<sub>**kind** python</sub>

```python
# @name Only a thousand digits to learn from
# @timeout 3600
def one_of_few(latent):
    size = best_size(by_bound, learn_x[:1000], latent)
    path = learn(by_bound, learn_x[:1000], new_x, latent, 4, size, looks=20)[1]
    return path.assign(latent=latent)


few = pd.concat(side_by_side(one_of_few, (20, 200)), ignore_index=True)
few_table = few.pivot(index="millions", columns="latent", values=["learned from", "new"])
few_table.columns = [f"{which}, {latent}" for which, latent in few_table.columns]
few_table.reset_index().round(1)
```

**Output**

| millions | learned from, 20 | learned from, 200 | new, 20 | new, 200 |
| --- | --- | --- | --- | --- |
| 0.2 | -112 | -136 | -142.9 | -169.5 |
| 0.4 | -103 | -122.3 | -142.7 | -159.4 |
| 0.6 | -95.6 | -114.7 | -142.7 | -154.4 |
| 0.8 | -89.5 | -109.3 | -143.7 | -151.9 |
| 1 | -84.2 | -105 | -145.3 | -149.1 |
| 1.2 | -79.9 | -101.3 | -147.4 | -147.4 |
| 1.4 | -76.4 | -98.2 | -149.5 | -146.3 |
| 1.6 | -73.2 | -95.8 | -151.7 | -145.9 |
| 1.8 | -70.6 | -93.9 | -154 | -145.5 |
| 2 | -68.6 | -91.9 | -155.8 | -145.3 |
| 2.2 | -66.3 | -90.1 | -157.6 | -145.1 |
| 2.4 | -64.8 | -88.5 | -159.5 | -145.3 |
| 2.6 | -63.1 | -87.4 | -161.2 | -145.7 |
| 2.8 | -61.7 | -86 | -163 | -145.8 |
| 3 | -60.8 | -84.9 | -164.6 | -145.8 |
| 3.2 | -59.5 | -83.8 | -165.7 | -146.3 |
| 3.4 | -58.7 | -82.7 | -167.3 | -146.9 |
| 3.6 | -57.7 | -81.7 | -168.1 | -147.2 |
| 3.8 | -57.1 | -81 | -169.7 | -147.6 |
| 4 | -56.4 | -79.9 | -170.8 | -147.7 |

### Is one draw enough?

The first part of the bound is an average over guesses. The paper takes a single one for each
picture. Here one and ten go side by side, each from two starts.

## One draw or ten

<sub>**kind** python</sub>

```python
# @name One draw or ten
# @timeout 3600
def with_draws(draws):
    return lambda weights, x, key: -bound(weights, x, key, draws).mean()


draw_size = best_size(by_bound, learn_x, 20)


def one_count(count, seed):
    path = learn(with_draws(count), learn_x, new_x, 20, 5, draw_size, looks=10, seed=seed)[1]
    return path.assign(draws=count, start=seed)


draws = pd.concat(side_by_side(one_count, (10, 10, 1, 1), (0, 1, 0, 1)), ignore_index=True)
draws_table = draws.pivot(index="millions", columns=["draws", "start"], values="new")
draws_table.columns = [f"{count}, start {seed + 1}" for count, seed in draws_table.columns]
draws_table.reset_index().round(1)
```

**Output**

| millions | 10, start 1 | 10, start 2 | 1, start 1 | 1, start 2 |
| --- | --- | --- | --- | --- |
| 0.5 | -119.4 | -123.4 | -120.6 | -121.7 |
| 1 | -113.9 | -115.4 | -114.7 | -115.9 |
| 1.5 | -110.6 | -112 | -111.6 | -112.6 |
| 2 | -108.7 | -109.8 | -109.6 | -110.6 |
| 2.5 | -107.2 | -108.4 | -108 | -109.2 |
| 3 | -106 | -107.2 | -107 | -107.8 |
| 3.5 | -105.1 | -106.4 | -106 | -107 |
| 4 | -104.5 | -105.7 | -105.2 | -106.3 |
| 4.5 | -103.8 | -105.1 | -104.6 | -105.6 |
| 5 | -103.4 | -104.6 | -104.2 | -105.2 |

## Why not the usual slope?

There was already a way to get a slope past a random draw: try some, and push toward the ones that
did well. It needs nothing but the score, and the paper turns it down as far too noisy. The table
has the variance of the slope that the encoder gets from one batch, before learning and at three
points on the way. A common way to calm it, taking off how well the others in the batch did, is
there as well.

## How noisy is each way to get the slope?

<sub>**kind** python</sub>

```python
# @name How noisy is each way to get the slope?
def usual_way(weights, x, key, compared=False):
    """The usual slope: draw, and push the encoder toward draws in proportion to how good they were.
    `compared` takes off how good the others in the batch were, a common way to calm it."""
    mean, spread = encode(weights, x)
    z = jax.lax.stop_gradient(mean + jnp.exp(spread / 2) * jax.random.normal(key, mean.shape))
    log_guess = log_normal(z, mean, spread)
    good = log_picture(weights, x, z) + log_normal(z) - log_guess
    if compared:
        good = good - (good.sum() - good) / (len(good) - 1)
    return -(jax.lax.stop_gradient(good) * log_guess).mean()


def usual_compared(weights, x, key):
    return usual_way(weights, x, key, compared=True)


def all_drawn(weights, x, key):
    """The paper's first version: the draw carries the slope, and the KL part is drawn too."""
    mean, spread = encode(weights, x)
    z = mean + jnp.exp(spread / 2) * jax.random.normal(key, mean.shape)
    good = log_picture(weights, x, z) + log_normal(z) - log_normal(z, mean, spread)
    return -good.mean()


SLOPES = {
    "the usual way": usual_way,
    "the usual way, compared": usual_compared,
    "all drawn": all_drawn,
    "KL by hand": by_bound,
}


@jax.jit
def variances(weights, x, key):
    """The variance of the encoder's slope over 200 draws for one batch, summed over weights."""
    out = {}
    for name, loss in SLOPES.items():

        def slope(k, loss=loss):
            each = jax.grad(loss)(weights, x, k)
            return jnp.concatenate(
                [part.ravel() for n in ("read", "mean", "spread") for part in each[n]]
            )

        keys = jax.random.split(key, 200)
        middle = jax.lax.map(slope, keys).mean(axis=0)
        off = jax.lax.map(lambda k, middle=middle: ((slope(k) - middle) ** 2).sum(), keys)
        out[name] = off.sum() / 199
    return out


noise = []
some = jnp.asarray(learn_x[:BATCH])
on_the_way, _ = learn(by_bound, learn_x, new_x, 20, 1, 0.01, looks=10)
start = first_weights(jax.random.PRNGKey(0), 20)
for seen, weights in (
    (0, start),
    (0.1, on_the_way[0]),
    (0.5, on_the_way[4]),
    (1, on_the_way[-1]),
):
    row = {way: float(v) for way, v in variances(weights, some, jax.random.PRNGKey(1)).items()}
    noise.append({"millions": seen} | row)
noise = pd.DataFrame(noise)
noise.round(1)
```

**Output**

| millions | KL by hand | all drawn | the usual way | the usual way, compared |
| --- | --- | --- | --- | --- |
| 0 | 1943 | 5065 | 1.681e+08 | 9.279e+05 |
| 0.1 | 717.3 | 853.4 | 1.56e+07 | 8.051e+05 |
| 0.5 | 1254 | 1395 | 1.648e+07 | 7.829e+05 |
| 1 | 1310 | 1450 | 1.609e+07 | 7.443e+05 |

## How likely is a digit?

The bound is only a bound. With three hidden numbers the true value, $\log p(x)$, can be worked out
closely, and then a third way can be compared, which has no encoder at all. *Monte Carlo EM* moves a
guess about for each digit until it fits, and teaches the decoder with that.

The paper estimates $\log p(x)$ by averaging over draws from the posterior. That average is known
to be unreliable ([Neal,
2008](https://radfordneal.wordpress.com/2008/08/17/the-harmonic-mean-of-the-likelihood-worst-monte-carlo-method-ever/)),
so here a grid finds where the hidden numbers can be, and weighted draws from around there do the
rest.

## How likely is a digit, all latent variables considered?

<sub>**kind** python</sub>

```python
# @name How likely is a digit, all latent variables considered?
GRID = 25


def log_joint(weights, x, z):
    return log_picture(weights, x, z) + log_normal(z)


@jax.jit
def log_likelihood(weights, x, key):
    """log p(x) for a model with three latent variables, the same way however it was learned.
    A grid says where the latent variables of a picture can be, and two rounds of draws from a
    normal distribution around there narrow it down. A last round weighs its draws."""
    side = jnp.linspace(-4, 4, GRID)
    grid = jnp.stack(jnp.meshgrid(side, side, side, indexing="ij"), axis=-1).reshape(-1, 3)
    score = layer(weights, "pixel", jnp.tanh(layer(weights, "draw", grid)))
    on_grid = x @ score.T - jax.nn.softplus(score).sum(axis=1) + log_normal(grid)

    def around(z, log_weight, least):
        share = jax.nn.softmax(log_weight)
        middle = share @ z
        off = z - middle
        return middle, (off * share[:, None]).T @ off + least * jnp.eye(3)

    def draws(picture, middle, wide, key, count):
        root = jnp.linalg.cholesky(wide)
        noise = jax.random.normal(key, (count, 3))
        z = middle + noise @ root.T
        log_drawn = log_normal(noise) - jnp.log(jnp.diag(root)).sum()
        return z, log_joint(weights, picture, z) - log_drawn

    def one(picture, on_grid, key):
        middle, wide = around(grid, on_grid, (side[1] - side[0]) ** 2 / 4)
        for k in jax.random.split(key, 2):
            middle, wide = around(*draws(picture, middle, 1.5 * wide, k, 300), 1e-5)
        _, log_weight = draws(picture, middle, 1.5 * wide, jax.random.fold_in(key, 2), 1000)
        return jax.nn.logsumexp(log_weight) - jnp.log(1000)

    keys = jax.random.split(key, len(x))
    return jax.lax.map(lambda a: one(*a), (x, on_grid, keys))
```

## The older way: Monte Carlo EM

<sub>**kind** python</sub>

```python
# @name The older way: Monte Carlo EM
def move(weights, x, z, far, key):
    """Hybrid Monte Carlo: ten small steps toward likelier latent variables, and accepted or not."""
    push = jax.grad(lambda z: log_joint(weights, x, z).sum())
    one, two = jax.random.split(key)
    start = jax.random.normal(one, z.shape)
    now, speed = z, start + far / 2 * push(z)
    for n in range(10):
        now = now + far * speed
        speed = speed + far * (1 if n < 9 else 0.5) * push(now)
    gain = log_joint(weights, x, now) + log_normal(speed)
    gain -= log_joint(weights, x, z) + log_normal(start)
    yes = jnp.log(jax.random.uniform(two, gain.shape)) < gain
    return jnp.where(yes[:, None], now, z), yes.mean()


@partial(jax.jit, static_argnames="rounds")
def rounds_of_em(rounds, size, x, state, key):
    def one_round(state, key):
        weights, squares, chains, far = state
        which, moving = jax.random.split(key)
        at = jax.random.randint(which, (BATCH,), 0, len(x))
        z, accepted = move(weights, x[at], chains[at], far, moving)
        far = far * jnp.where(accepted > 0.9, 1.02, 0.98)  # the paper keeps 90% accepted
        for _ in range(5):
            slope = jax.grad(lambda w: -log_picture(w, x[at], z).mean())(weights)
            slope = jax.tree.map(lambda s, w: s + w / len(x), slope, weights)
            squares = jax.tree.map(lambda q, s: q + s**2, squares, slope)
            weights = jax.tree.map(
                lambda w, s, q: w - size * s / (jnp.sqrt(q) + 1e-8), weights, slope, squares
            )
        return (weights, squares, chains.at[at].set(z), far), None

    return jax.lax.scan(one_round, state, jax.random.split(key, rounds))[0]


def by_monte_carlo_em(x, millions, size, hidden=100, latent=3, looks=10, seed=0):
    """No encoder. Each digit keeps its own latent variables, and they move before every five steps
    of the decoder."""
    x, rounds = jnp.asarray(x), round(millions * 1e6 / (5 * BATCH) / looks)
    one, two, three = jax.random.split(jax.random.PRNGKey(seed), 3)
    weights = first_weights(one, latent, hidden)
    chains = jax.random.normal(two, (len(x), latent))
    state = weights, jax.tree.map(jnp.zeros_like, weights), chains, jnp.float32(0.05)
    for key in jax.random.split(three, looks):
        state = rounds_of_em(rounds, size, x, state, key)
        yield state[0]
```

## Three ways, few digits and many

<sub>**kind** python</sub>

```python
# @name Three ways, few digits and many
# @timeout 7200
JUDGED, LOOKS = 300, 5  # pictures of each kind to work out the likelihood of, and how often


def one_likelihood(count, way):
    """One way to learn from so many digits, and log p(x) of digits learned from and new ones."""
    some, key = learn_x[:count], jax.random.PRNGKey(0)

    def likely(weights, x):
        return float(log_likelihood(weights, jnp.asarray(x[:JUDGED]), key).mean())

    if way in WAYS:
        size = best_size(WAYS[way], some, 3, hidden=100)
        on_the_way = learn(WAYS[way], some, new_x, 3, MILLIONS, size, hidden=100, looks=LOOKS)[0]
    else:
        early = {size: next(by_monte_carlo_em(some, 0.1, size, looks=1)) for size in SIZES}
        size = max(SIZES, key=lambda s: likely(early[s], some))
        on_the_way = by_monte_carlo_em(some, MILLIONS, size, looks=LOOKS)
    return [
        {"digits": count, "way": way, "millions": MILLIONS * (n + 1) / LOOKS}
        | {"of": which, "log p(x)": likely(weights, x)}
        for n, weights in enumerate(on_the_way)
        for which, x in (("learned from", some), ("new", new_x))
    ]


likelihoods = [(count, way) for way in ("Monte Carlo EM", *WAYS) for count in (1000, 50000)]
likelihoods = side_by_side(one_likelihood, *zip(*likelihoods, strict=True))
marginal = pd.DataFrame([row for rows in likelihoods for row in rows])
marginal[marginal["millions"] == MILLIONS].pivot(
    index=["digits", "of"], columns="way", values="log p(x)"
).reset_index().round(1)
```

**Output**

| digits | of | Monte Carlo EM | the paper's way | wake and sleep |
| --- | --- | --- | --- | --- |
| 1000 | learned from | -98.6 | -105.8 | -128.2 |
| 1000 | new | -143 | -140.3 | -144.5 |
| 50000 | learned from | -133.7 | -127.6 | -139.9 |
| 50000 | new | -133 | -129.7 | -140.3 |

## How likely new digits are, while learning

<sub>**kind** python</sub>

```python
# @name How likely new digits are, while learning
plt.style.use("strata")


def draw_marginal(rows):
    fig, (few_ax, many_ax) = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (count, some) in zip((few_ax, many_ax), rows.groupby("digits"), strict=True):
        for (way, which), path in some.groupby(["way", "of"]):
            new = which == "new"
            ax.plot(
                path["millions"],
                path["log p(x)"],
                color=COLORS[way],
                ls="-" if new else ":",
                label=way if new else None,
            )
        ax.set_title(f"{count:,} digits to learn from")
        ax.set_xlabel("millions of digits seen")
    few_ax.set_ylabel("log p(x) (dotted: learned from)")
    many_ax.legend()
    fig.tight_layout()
    return fig


draw_marginal(marginal)
```

![cell output](results/2.png)

## A map of the digits

With two hidden numbers, everything the model knows fits on a page.

## Two latent variables, drawn as a map

<sub>**kind** python</sub>

```python
# @name Two latent variables, drawn as a map
from scipy.stats import norm

plt.style.use("strata")
two_size = best_size(by_bound, learn_x, 2)
two_on_the_way, _ = learn(by_bound, learn_x, new_x, 2, 2, two_size, looks=2)
two = two_on_the_way[-1]


def draw_map(weights, x, kind, across=16):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.4))
    mean = np.asarray(encode(weights, jnp.asarray(x))[0])
    for digit in range(10):
        left.scatter(*mean[kind == digit].T, s=4, alpha=0.5, color=plt.cm.tab10(digit), label=digit)
    below = {"loc": "upper center", "bbox_to_anchor": (0.5, -0.06)}
    left.legend(markerscale=4, ncols=10, columnspacing=0.8, handletextpad=0, **below)
    left.set_title("Where the encoder puts 5,000 new digits")
    # Evenly spread over the chance of each latent value, as in the paper.
    side = norm.ppf((np.arange(across) + 0.5) / across)
    z = np.array([(a, b) for b in side[::-1] for a in side])
    chance = jax.nn.sigmoid(layer(weights, "pixel", jnp.tanh(layer(weights, "draw", z))))
    tiles = np.asarray(chance).reshape(across, across, 28, 28).swapaxes(1, 2)
    right.imshow(tiles.reshape(28 * across, -1), cmap="gray_r")
    right.set_title("What the decoder draws there")
    right.set_axis_off()
    fig.tight_layout()
    return fig


draw_map(two, new_x[:5000], new_kind[:5000])
```

![cell output](results/3.png)

## Clothes

The same comparison on pictures of clothes, with 5 million seen.

## Clothes in place of digits

<sub>**kind** python</sub>

```python
# @name Clothes in place of digits
# @fetch clothes_train https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-images-idx3-ubyte.gz
# @fetch clothes_test https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-images-idx3-ubyte.gz
# @timeout 3600
worn, new_worn = pictures(clothes_train, 0)[:50000], pictures(clothes_test, 1)


def one_wardrobe(latent, way):
    size = best_size(WAYS[way], worn, latent)
    path = learn(WAYS[way], worn, new_worn, latent, 5, size, looks=10)[1]
    return path.assign(latent=latent, way=way)


worn_asked = [(latent, way) for latent in (200, 20, 3) for way in WAYS]
clothes = side_by_side(one_wardrobe, *zip(*worn_asked, strict=True))
clothes = pd.concat(clothes, ignore_index=True)
clothes[clothes["millions"] == 5].pivot(
    index="latent", columns="way", values="new"
).reset_index().round(1)
```

**Output**

| latent | the paper's way | wake and sleep |
| --- | --- | --- |
| 3 | -262.1 | -271 |
| 20 | -250.2 | -255.9 |
| 200 | -251.9 | -336.7 |

## The paper, sentence by sentence

Each line is something the paper says, with what this notebook found. A line *holds* when it passes
a mark that was set before the results.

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


def leads(rows, after):
    """For each number of latent variables, how far the paper's way is ahead on new pictures: the
    least it ever was once `after` million were seen, and at the end."""
    lead = rows.pivot(index="millions", columns=["latent", "way"], values="new")
    lead = lead.xs("the paper's way", axis=1, level="way") - lead.xs(
        "wake and sleep", axis=1, level="way"
    )
    out = pd.DataFrame({"least": lead[lead.index > after].min(), "last": lead.iloc[-1]})
    return out.sort_index()


def listed(values, digits=1):
    return ", ".join(f"{v:.{digits}f}" for v in values)


lead = leads(bounds, after=1)
end = bounds[bounds["millions"] == bounds["millions"].max()]
end = end[end["way"] == "the paper's way"].set_index("latent")
gap = end["learned from"] - end["new"]
drawn = draws.groupby(["millions", "draws"])["new"].mean().unstack()
behind = (drawn[10] - drawn[1])[drawn.index > drawn.index.max() / 2]
usual = noise["the usual way"] / noise["KL by hand"]
by_hand = noise["all drawn"] / noise["KL by hand"]
final = marginal[(marginal["millions"] == marginal["millions"].max()) & (marginal["of"] == "new")]
final = final.pivot(index="digits", columns="way", values="log p(x)")
ahead = final.sub(final["the paper's way"], axis=0).mul(-1)

claims = pd.DataFrame(
    [
        (
            "It ends at a better bound than wake and sleep, for every number of latent variables",
            f"ahead by {listed(lead['last'])} with 3, 5, 10, 20 and 200",
            word(lead["last"] >= 1),
        ),
        (
            "It gets there faster",
            f"never less than {lead['least'].min():.1f} ahead after the first million digits",
            word(lead["least"] > 0),
        ),
        (
            "More latent variables than needed do not overfit",
            f"new digits: {end['new'][20]:.1f} with 20, {end['new'][200]:.1f} with 200; ahead on "
            f"the ones learned from by {gap[20]:.1f} and {gap[200]:.1f}",
            word([end["new"][200] >= end["new"][20] - 1, gap[200] <= gap[20] + 1]),
        ),
        (
            "One draw for each digit is enough in batches of 100",
            f"behind ten draws by {listed(behind)} over the second half, from two starts",
            word(behind <= 1),
        ),
        (
            "The usual slope is far too noisy",
            f"{usual.min():,.0f} to {usual.max():,.0f} times the variance",
            word(usual >= 10),
        ),
        (
            "Working out the KL part by hand gives less noise",
            f"drawing it gives {listed(by_hand, 2)} times the variance",
            word(by_hand > 1),
        ),
        (
            "New digits are more likely than after wake and sleep",
            f"by {listed(ahead['wake and sleep'])} with 1,000 and 50,000 to learn from",
            word(ahead["wake and sleep"] > 0),
        ),
        (
            "Monte Carlo EM cannot keep up when there is a lot to learn from",
            f"behind by {listed(ahead['Monte Carlo EM'])} with 1,000 and 50,000",
            word([ahead["Monte Carlo EM"][50000] > 0]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| It ends at a better bound than wake and sleep, for every number of latent variables | ahead by 9.2, 8.4, 7.8, 14.4, 41.0 with 3, 5, 10, 20 and 200 | holds |
| It gets there faster | never less than 2.2 ahead after the first million digits | holds |
| More latent variables than needed do not overfit | new digits: -101.5 with 20, -105.8 with 200; ahead on the ones learned from by 2.0 and 0.8 | in part |
| One draw for each digit is enough in batches of 100 | behind ten draws by 0.8, 0.7, 0.7, 0.7, 0.7 over the second half, from two starts | holds |
| The usual slope is far too noisy | 12,285 to 86,557 times the variance | holds |
| Working out the KL part by hand gives less noise | drawing it gives 2.61, 1.19, 1.11, 1.11 times the variance | holds |
| New digits are more likely than after wake and sleep | by 4.1, 10.6 with 1,000 and 50,000 to learn from | holds |
| Monte Carlo EM cannot keep up when there is a lot to learn from | behind by 2.7, 3.3 with 1,000 and 50,000 | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. No mark was made
easier. What differs from the paper, and what was settled later:

- **More hidden numbers.** The paper says only that more of them do not lead to more overfitting,
  and that much holds: 200 are less far ahead on their own digits than 20. The mark asks for more,
  that new digits do not lose out by over 1 nat, and they lose 4.3. The digits learned from lose
  out as well, so this is not overfitting.
- **How long.** The paper goes on to 100 million digits seen. A trial here stopped at 5 million,
  where 200 hidden numbers were still gaining, so every run was made twice as long before the
  results below. The clothes, and one draw against ten, stop at 5 million.
- **The digits** are turned into ink and no ink once, with each grey as the chance of ink. The
  paper does not say how it treats greys, so the numbers here are for comparing ways, not for
  comparing with its figures.
- **How likely a digit is** comes from a grid and weighted draws, not from the paper's own
  estimate. It was checked against 400,000 plain draws. 300 digits of each kind are judged.
- **The slope with the others' average taken off** and **the clothes** were added after the trial,
  with the same marks.
- **Two tests were made stricter after a code review.** Both had looked only at the last moment of
  a run. One draw now has to keep up with ten at every look of the second half, from two starts.
  With 1,000 digits, each size is now judged on new digits at its best moment, and what had been
  *holds* became *in part*.

A cell that says *not tested* is one that this notebook cannot answer.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
own, here = claims["verdict"], claims["here"]
worn_lead = leads(clothes, after=1)
few_best = few.groupby("latent")["new"].max()
few_end = few[few["millions"] == few["millions"].max()].set_index("latent")
few_gap = few_end["learned from"] - few_end["new"]
calmer = noise["the usual way, compared"] / noise["KL by hand"]

MAIN = [
    (
        "It learns faster and ends better than wake and sleep, for any number of latent variables",
        "section 5; its figure 2",
        (f"{here[0]}; {here[1]}", word(own[[0, 1]] == "holds")),
        (
            f"clothes: ahead by {listed(worn_lead['last'])} with 3, 20 and 200",
            word(worn_lead["last"] >= 1),
        ),
    ),
    (
        "More latent variables than needed do not overfit",
        "section 5; its figure 2",
        (here[2], own[2]),
        (
            f"with 1,000 digits, new ones at their best: {few_best[20]:.1f} with 20, "
            f"{few_best[200]:.1f} with 200; at the end ahead on the ones learned from by "
            f"{few_gap[20]:.1f} and {few_gap[200]:.1f}",
            word([few_best[200] >= few_best[20] - 1, few_gap[200] <= few_gap[20] + 1]),
        ),
    ),
    (
        "One random draw for each digit is enough in batches of 100",
        "section 2.3",
        (here[3], own[3]),
        NOTHING,
    ),
    (
        "Its slope is far less noisy than the usual one",
        "sections 2.2 and 2.4",
        (here[4], own[4]),
        (
            "the usual one with the others' average taken off: "
            f"{calmer.min():,.0f} to {calmer.max():,.0f} times the variance",
            word(calmer >= 10),
        ),
    ),
    (
        "Working out the KL part by hand makes it less noisy still",
        "section 2.3",
        (here[5], own[5]),
        NOTHING,
    ),
    (
        "New digits are more likely than after wake and sleep, and than after Monte Carlo EM when "
        "there is a lot to learn from",
        "section 5; its figure 3",
        (f"wake and sleep: {here[6]}; Monte Carlo EM: {here[7]}", word(own[[6, 7]] == "holds")),
        NOTHING,
    ),
    ("It works on pictures of a face, in greys", "section 5; its figure 2", NOTHING, NOTHING),
]
main_claims = pd.DataFrame(
    [(claim, where, *on, *beyond) for claim, where, on, beyond in MAIN],
    columns=["main claim", "where", "on its own setup", "there", "beyond it", "beyond"],
)
main_claims
```

**Output**

| main claim | where | on its own setup | there | beyond it | beyond |
| --- | --- | --- | --- | --- | --- |
| It learns faster and ends better than wake and sleep, for any number of latent variables | section 5; its figure 2 | ahead by 9.2, 8.4, 7.8, 14.4, 41.0 with 3, 5, 10, 20 and 200; never less than 2.2 ahead after the first million digits | holds | clothes: ahead by 8.9, 5.7, 84.8 with 3, 20 and 200 | holds |
| More latent variables than needed do not overfit | section 5; its figure 2 | new digits: -101.5 with 20, -105.8 with 200; ahead on the ones learned from by 2.0 and 0.8 | in part | with 1,000 digits, new ones at their best: -142.7 with 20, -145.1 with 200; at the end ahead on the ones learned from by 114.4 and 67.8 | in part |
| One random draw for each digit is enough in batches of 100 | section 2.3 | behind ten draws by 0.8, 0.7, 0.7, 0.7, 0.7 over the second half, from two starts | holds |  | not tested |
| Its slope is far less noisy than the usual one | sections 2.2 and 2.4 | 12,285 to 86,557 times the variance | holds | the usual one with the others' average taken off: 478 to 1,122 times the variance | holds |
| Working out the KL part by hand makes it less noisy still | section 2.3 | drawing it gives 2.61, 1.19, 1.11, 1.11 times the variance | holds |  | not tested |
| New digits are more likely than after wake and sleep, and than after Monte Carlo EM when there is a lot to learn from | section 5; its figure 3 | wake and sleep: by 4.1, 10.6 with 1,000 and 50,000 to learn from; Monte Carlo EM: behind by 2.7, 3.3 with 1,000 and 50,000 | holds |  | not tested |
| It works on pictures of a face, in greys | section 5; its figure 2 |  | not tested |  | not tested |

## Use it

- **Your own data.** `learn(by_bound, x, new, latent, millions, size)` takes rows of zeros and ones
  to learn from, new ones to watch, and gives the weights along the way and the bound. For other
  kinds of numbers, change `log_picture`: it is the only place that knows what a pixel is.
- **Draw something new.** Draw `z` from a standard normal, and hand it to the decoder as `draw_map`
  does.
- **Watch new examples.** With few to learn from, stop when their bound stops going up.
- **Cite the paper** for the idea: Kingma and Welling, *Auto-Encoding Variational Bayes*, ICLR
  2014. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) of Zalando Research.*
