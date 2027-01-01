# Understanding Black-box Predictions via Influence Functions, rebuilt

Pang Wei Koh and Percy Liang, ICML 2017, best paper
([paper](https://arxiv.org/abs/1703.04730)).

A model learns from thousands of examples and then says something odd. Which of them made it say
so? You could take each one out and learn again. *Understanding Black-box Predictions via Influence
Functions* brought an old formula from statistics that says what would happen, without learning
again, and made it work for models with thousands of weights and more. It then used it to explain
models, to find out why one fails, and to find wrong labels.

This notebook writes the formula out, and checks it the honest way: it takes examples out, one at a
time, and learns again. Then it does the same where the paper stopped, with large groups of
examples, other patients and other mail.

**What came out**

- For a simple classifier the formula is as good as exact. For 2,500 pictures of digits, each
  really taken out, the correlation with what happened is above 0.9999. The quick way, which looks
  at 50,000 pictures drawn at random, some of them twice, gets 0.99 to 1.00.
- For a small neural network it gets the order right, 0.91 where the paper has 0.86, but says too
  much. What happened was about 0.6 times what it said. Each picture was followed for 1,000 more
  steps, not the paper's 30,000, and the change was still growing. In deeper networks it is known
  to break down ([Basu and others, 2021](https://arxiv.org/abs/2006.14651)).
- Neither closeness nor the loss is enough. Pictures that look like the new one have a correlation
  of only 0.17 with what taking them out does.
- Four children among 20,000 patients make a model wrong about almost every other child, and the
  formula puts those four first for 99% of them. It does so for all 29 other small groups tried.
  How strong this is depends on how the columns are scaled, which the paper does not say. With one
  choice the model is not misled at all, and with another the four are 45 times ahead of the next,
  close to the paper's 30 to 40.
- It finds wrong labels in mail better than the loss does, 55 against 45% after a tenth is checked.
  That depends on a setting the paper does not give. With the weights held back 1,000 times as
  firmly, the loss finds more.
- That setting matters more than the checking. Held back 100 times as firmly, and with no mail
  checked at all, the model tells 95.7% of new mail right. At the paper's setting, checking a tenth
  of the mail by influence gets it to 94.0%.
- For large groups it says far too little. Take out the tenth of the pictures that helped a digit
  the most, and the loss goes up more than twice as much as the formula says. For a tenth drawn at
  random it is about right. [Koh and others (2019)](https://arxiv.org/abs/1905.13289) found that for
  groups the formula says too little, yet puts them in the right order.

Not tested: the paper's photos of dogs and fish. On them it compares two kinds of model, and changes
training pictures in a way nobody can see to turn an answer round.

Press **Run All**. The first run downloads 66 MB. The rest takes about 40 minutes on four cores.

## Read the digits

<sub>**kind** python</sub>

```python
# @name Read the digits
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
import gzip

import numpy as np
import pandas as pd


def numbers(path, header):
    return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8, offset=header)


# Each picture is a row of 28 x 28 = 784 pixels. The paper learns from 55,000.
learn_x = numbers(digits_train, 16).reshape(-1, 784)[:55000]
learn_y = numbers(digits_train_labels, 8)[:55000].astype(int)
new_x = numbers(digits_test, 16).reshape(-1, 784)
new_y = numbers(digits_test_labels, 8).astype(int)
pd.DataFrame({"digits": ["to learn from", "new"], "pictures": [len(learn_y), len(new_y)]})
```

**Output**

| digits | pictures |
| --- | --- |
| to learn from | 55000 |
| new | 10000 |

## Which pictures made the model do that?

A model gets a new digit wrong. Which of the 55,000 pictures it learned from are to blame? The
honest way to find out is to take one out, learn again without it and see what changes, 55,000 times
over. The paper's formula guesses all those changes at once, without learning again:

$$\text{loss}(z_\text{new}) \text{ changes by} \approx
\frac{1}{n}\, \nabla L(z_\text{new})^\top H^{-1} \nabla L(z)$$

Here $z$ is the picture taken out. $\nabla L(z)$ is the slope of its loss, the way that picture
pushes the weights, and $H$, the Hessian, says how firmly all the others hold them. Statistics has
had this since the 1970s, as the paper says. New were the shortcuts that make it work for a model
with thousands of weights or more, and what to use it for.

The first test is the paper's own: a softmax classifier on MNIST, five new digits it gets wrong, and
for each of them the 500 pictures that the formula says matter most. Each of those 2,500 is really
taken out.

## A softmax classifier, and what each picture did to it

<sub>**kind** python</sub>

```python
# @name A softmax classifier, and what each picture did to it
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

DECAY = 0.01  # the paper's L2


def chances(scores):
    out = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return out / out.sum(axis=-1, keepdims=True)


def loss_of(weights, x, y):
    """The loss on each picture. `weights` has a row for each pixel and a column for each digit."""
    scores = x @ weights
    scores -= scores.max(axis=1, keepdims=True)
    return np.log(np.exp(scores).sum(axis=1)) - scores[np.arange(len(y)), y]


class Softmax:
    """Learn from pictures `x` with answers `y`, down to the very bottom of the loss. The paper's
    formulas hold only there."""

    def __init__(self, x, y, kinds=10):
        self.x, self.y, self.right = x, y, np.eye(kinds)[y]
        shape = (x.shape[1], kinds)

        def loss_and_slope(flat):
            weights = flat.reshape(shape)
            loss = loss_of(weights, x, y).mean() + DECAY / 2 * (weights**2).sum()
            return loss, self.slope(weights).ravel()

        start = minimize(loss_and_slope, np.zeros(shape).ravel(), jac=True, method="L-BFGS-B")
        self.weights = start.x.reshape(shape)
        for _ in range(50):
            self.factor = cho_factor(self.hessian(), check_finite=False)
            slope = self.slope(self.weights)
            if abs(slope).max() < 1e-11 * abs(x).max():
                break
            step = self.solve(slope).ravel()
            before = loss_and_slope(self.weights.ravel())[0]
            while loss_and_slope(self.weights.ravel() - step)[0] > before + 1e-12:
                step = step / 2
            self.weights = self.weights - step.reshape(shape)
        else:
            raise ValueError("it did not get to the bottom; try columns of about the same size")
        self.chance = chances(x @ self.weights)

    def slope(self, weights):
        off = chances(self.x @ weights) - self.right
        return self.x.T @ off / len(self.x) + DECAY * weights

    def hessian(self):
        """How the slope changes with every weight: 7,840 rows and as many columns."""
        chance, (pixels, kinds) = chances(self.x @ self.weights), self.weights.shape
        out = np.empty((kinds, pixels, kinds, pixels))
        for a in range(kinds):
            for b in range(a, kinds):
                much = chance[:, a] * ((a == b) - chance[:, b])
                out[a, :, b] = (self.x * much[:, None]).T @ self.x / len(self.x)
                out[b, :, a] = out[a, :, b].T
        out = out.reshape(pixels * kinds, -1)
        out[np.diag_indices(len(out))] += DECAY
        return out

    def solve(self, slopes):
        """The Hessian's inverse times one slope, or times a stack of them."""
        turned = np.moveaxis(slopes, -1, -2)
        flat = turned.reshape(-1, self.weights.size).T
        solved = cho_solve(self.factor, flat, check_finite=False).T.reshape(turned.shape)
        return np.moveaxis(solved, -1, -2)

    def slope_at(self, x, y):
        """The slope of the loss on a single picture."""
        off = chances(x @ self.weights)
        off[y] -= 1
        return np.outer(x, off)

    def predicted(self, direction):
        """How the loss on a new picture should change when each picture learned from is taken
        out. `direction` is the inverse Hessian times the slope of that loss."""
        own = ((self.x @ direction) * (self.chance - self.right)).sum(axis=1)
        # As in the paper, each picture carries its share of the weight decay with it.
        return (own + DECAY * (self.weights * direction).sum()) / len(self.x)

    def without(self, groups, together=25):
        """Learn again without each group of pictures, to the bottom. One set of weights each."""
        out = []
        for at in range(0, len(groups), together):
            some = groups[at : at + together]
            stack = np.repeat(self.weights[None], len(some), axis=0)
            # The mean is over the pictures that are left. Times their share, here on both sides.
            left = 1 - np.array([len(group) for group in some])[:, None, None] / len(self.x)
            for _ in range(200):
                scores = self.x @ np.concatenate(stack, axis=1)
                off = chances(scores.reshape(len(self.x), len(some), -1)) - self.right[:, None]
                for n, group in enumerate(some):
                    off[group, n] = 0
                slopes = (self.x.T @ off.reshape(len(self.x), -1)) / len(self.x)
                slopes = slopes.reshape(len(slopes), len(some), -1).swapaxes(0, 1)
                slopes += DECAY * left * stack
                if abs(slopes).max() < 1e-9:
                    break
                stack = stack - self.solve(slopes)
            else:
                raise ValueError("it did not get to the bottom")
            out += list(stack)
        return out
```

## Take one picture out, and learn again

<sub>**kind** python</sub>

```python
# @name Take one picture out, and learn again
# @timeout 3600
x, x_new = learn_x / 255, new_x / 255
ten = Softmax(x, learn_y)
missed = np.flatnonzero((x_new @ ten.weights).argmax(axis=1) != new_y)
asked = np.random.default_rng(0).choice(missed, 5, replace=False)


def shortcut(model, slope, repeats, steps=5000, scale=25, seed=0):
    """The paper's quick guess at the inverse Hessian times a slope. Each step looks at a single
    picture. `scale` keeps the steps from growing."""
    rng, total = np.random.default_rng(seed), 0
    for _ in range(repeats):
        guess = slope.copy()
        for n in rng.integers(0, len(model.x), steps):
            much = model.chance[n] * (model.x[n] @ guess)
            much -= model.chance[n] * much.sum()
            guess += slope - DECAY / scale * guess - np.outer(model.x[n] / scale, much)
        total = total + guess / scale
    return total / repeats


def fits(rows, said="predicted"):
    """For each new picture, the correlation of what was said with what happened, and how much
    happened for each 1 that was said."""
    out = []
    for new, some in rows.groupby("new digit"):
        slope = np.polyfit(some[said], some["actual"], 1)[0]
        out.append(
            {"new digit": new, "r": np.corrcoef(some[said], some["actual"])[0, 1], "slope": slope}
        )
    return pd.DataFrame(out)


rows = []
for new in asked:
    slope = ten.slope_at(x_new[new], new_y[new])
    exact = ten.predicted(ten.solve(slope))
    quick = {n: ten.predicted(shortcut(ten, slope, n)) for n in (10, 1)}
    most = np.argsort(-abs(exact))[:500]
    again = ten.without([[n] for n in most])
    before = loss_of(ten.weights, x_new[[new]], new_y[[new]])[0]
    rows.append(
        pd.DataFrame(
            {
                "new digit": new,
                "taken out": most,
                "predicted": exact[most],
                "quick, 10 repeats": quick[10][most],
                "quick, 1 repeat": quick[1][most],
                "actual": [loss_of(w, x_new[[new]], new_y[[new]])[0] - before for w in again],
            }
        )
    )
removed = pd.concat(rows, ignore_index=True)
ways = ("predicted", "quick, 10 repeats", "quick, 1 repeat")
fits_by_way = [fits(removed, way).assign(formula=way) for way in ways]
pd.concat(fits_by_way, ignore_index=True)[["formula", "new digit", "r", "slope"]].round(4)
```

**Output**

| formula | new digit | r | slope |
| --- | --- | --- | --- |
| predicted | 2037 | 1 | 1.008 |
| predicted | 2298 | 1 | 1.006 |
| predicted | 3954 | 1 | 1.007 |
| predicted | 4886 | 1 | 1.004 |
| predicted | 7850 | 1 | 1.005 |
| quick, 10 repeats | 2037 | 0.9962 | 1.037 |
| quick, 10 repeats | 2298 | 0.9979 | 1.01 |
| quick, 10 repeats | 3954 | 0.9944 | 0.9634 |
| quick, 10 repeats | 4886 | 0.9983 | 1.028 |
| quick, 10 repeats | 7850 | 0.9984 | 1.025 |
| quick, 1 repeat | 2037 | 0.9881 | 0.8102 |
| quick, 1 repeat | 2298 | 0.978 | 0.8167 |
| quick, 1 repeat | 3954 | 0.9749 | 0.9206 |
| quick, 1 repeat | 4886 | 0.9811 | 1.101 |
| quick, 1 repeat | 7850 | 0.9896 | 0.8747 |

### Taking out many at once

The formula is made for a single picture out of 55,000, and the paper leaves larger groups for
later work. Here up to a fifth is taken out: pictures drawn at random, or the ones that are said to
have helped the most. The guess for a group is the sum of its pictures' guesses, and the model
really learns again on the pictures that are left. [Koh and others
(2019)](https://arxiv.org/abs/1905.13289) studied this closely.

## Take many pictures out

<sub>**kind** python</sub>

```python
# @name Take many pictures out
# @timeout 3600
SHARES = (0.001, 0.01, 0.05, 0.1, 0.2)


def take_out_many(new, seed):
    """Groups of pictures, drawn at random or the ones said to have helped the most."""
    slope = ten.slope_at(x_new[new], new_y[new])
    change = ten.predicted(ten.solve(slope))
    ways = {"drawn at random": np.random.default_rng(seed).permutation(len(ten.y))}
    ways["the most helpful"] = np.argsort(-change)
    sizes = [
        (way, share, order[: int(share * len(ten.y))])
        for way, order in ways.items()
        for share in SHARES
    ]
    before = loss_of(ten.weights, x_new[[new]], new_y[[new]])[0]
    again = ten.without([group for _, _, group in sizes])
    return [
        {
            "new digit": new,
            "taken out": way,
            "share, %": 100 * share,
            "predicted": change[group].sum(),
            "actual": loss_of(weights, x_new[[new]], new_y[[new]])[0] - before,
        }
        for (way, share, group), weights in zip(sizes, again, strict=True)
    ]


many = pd.DataFrame([row for n, new in enumerate(asked) for row in take_out_many(new, n)])
many.groupby(["taken out", "share, %"])[["predicted", "actual"]].mean().reset_index().round(3)
```

**Output**

| taken out | share, % | predicted | actual |
| --- | --- | --- | --- |
| drawn at random | 0.1 | -0.001 | -0.001 |
| drawn at random | 1 | 0.001 | 0.001 |
| drawn at random | 5 | -0.011 | -0.012 |
| drawn at random | 10 | -0.021 | -0.023 |
| drawn at random | 20 | -0.006 | -0.007 |
| the most helpful | 0.1 | 0.441 | 0.491 |
| the most helpful | 1 | 1.638 | 2.642 |
| the most helpful | 5 | 2.699 | 5.741 |
| the most helpful | 10 | 3.083 | 7.232 |
| the most helpful | 20 | 3.34 | 8.776 |

### A network that has not settled

The formula needs a loss shaped like a bowl, and a model at the bottom of it. A neural network has
neither. The paper tries it all the same on a small one: seven layers, 2,616 numbers to learn, a
tenth of the digits.

It trains for 500,000 steps, and then for 30,000 more without a picture. That is too much for a
notebook, so this one trains for 6,000 steps, goes down further with every digit in view, and then
takes 1,000 more steps without the picture, on the same batches as with it. It asks about three new
digits and the 16 pictures that are said to matter most to each, where the paper takes 100.

The Hessian here leaves out the part that can be negative (Gauss-Newton), and 0.01 is added to it,
as in the paper.

## A small convolutional network

<sub>**kind** python</sub>

```python
# @name A small convolutional network
# @timeout 7200
import os

# Four things at a time. This has to be said before JAX starts.
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"

import jax
import jax.numpy as jnp

# Seven layers with 2,616 numbers to learn, as in the paper. Five look through windows of 3 x 3
# pixels: how many channels go in and come out, and how far the window moves.
WINDOWS = [(1, 8, 1), (8, 8, 2), (8, 8, 1), (8, 8, 2), (8, 8, 1)]
SHAPES = [(9 * a, b) for a, b, _ in WINDOWS] + [(8, 10), (10, 10)]
COUNT = sum(a * b + b for a, b in SHAPES)
FEW, BATCH, WEAK = 5500, 500, 0.001  # a tenth of the digits, batch size, weight decay
EACH = 16  # how many pictures to take out for each new digit asked about
few_x = jnp.array(learn_x[:FEW].reshape(-1, 28, 28, 1) / 255, jnp.float32)
few_y = jnp.array(learn_y[:FEW])


def layers_of(flat):
    out, at = [], 0
    for a, b in SHAPES:
        out.append((flat[at : at + a * b].reshape(a, b), flat[at + a * b : at + a * b + b]))
        at += a * b + b
    return out


def scores_of(flat, now):
    layers = layers_of(flat)
    for (_, _, move), (weights, offset) in zip(WINDOWS, layers, strict=False):
        side, edged = now.shape[1], jnp.pad(now, ((0, 0), (1, 1), (1, 1), (0, 0)))
        seen = [
            edged[:, i : i + side : move, j : j + side : move] for i in range(3) for j in range(3)
        ]
        now = jnp.tanh(jnp.concatenate(seen, axis=-1) @ weights + offset)
    now = jnp.tanh(now @ layers[-2][0] + layers[-2][1])
    return now.mean(axis=(1, 2)) @ layers[-1][0] + layers[-1][1]


def net_loss(flat, pictures, answers):
    """The loss on each picture."""
    chance = jax.nn.log_softmax(scores_of(flat, pictures))
    return -jnp.take_along_axis(chance, answers[:, None], axis=1)[:, 0]


# To save memory, the pictures are looked at 125 at a time.
CHUNKS = [a.reshape(44, 125, *a.shape[1:]) for a in (few_x, few_y)]
QUARTERS = [a.reshape(4, 11, *a.shape[1:]) for a in CHUNKS]


def add_up(part, chunks):
    start = jnp.zeros(jax.eval_shape(part, *(a[0] for a in chunks)).shape)
    return jax.lax.scan(lambda total, chunk: (total + part(*chunk), None), start, chunks)[0]


def slope_sum(flat, chunks):
    return add_up(lambda x, y: jax.grad(lambda f: net_loss(f, x, y).sum())(flat), chunks)


def bend_sum(flat, chunks):
    """The Hessian of the loss, summed, without the part that can be negative (Gauss-Newton)."""

    def part(x, y):
        chance = jax.nn.softmax(scores_of(flat, x))
        each = jax.vmap(jax.jacrev(lambda f, one: scores_of(f, one[None])[0]), (None, 0))(flat, x)
        each -= jnp.einsum("nk,nkp->np", chance, each)[:, None]
        rows = (each * jnp.sqrt(chance)[:, :, None]).reshape(-1, COUNT)
        return rows.T @ rows

    return add_up(part, chunks)


def on_four(what):
    """Give each processor a quarter of the pictures, and add up."""
    each = jax.pmap(lambda f, q: jax.lax.psum(what(f, q), "all"), "all", in_axes=(None, 0))
    return lambda flat: each(jnp.asarray(flat), QUARTERS)[0]


slope_on_four, bend_on_four = on_four(slope_sum), on_four(bend_sum)
loss_on_four = on_four(lambda f, q: add_up(lambda x, y: net_loss(f, x, y).sum(), q))


def height_and_slope(flat):
    """The whole loss, decay included, and its slope."""
    height = float(loss_on_four(flat)) / FEW + WEAK / 2 * float(flat @ flat)
    return height, np.asarray(slope_on_four(flat), float) / FEW + WEAK * np.asarray(flat, float)


def bend_of(flat):
    return np.asarray(bend_on_four(flat), float) / FEW + WEAK * np.eye(COUNT)


def adam_step(size, out=FEW, shared=False):
    """One step of the paper's way to learn: Adam, 500 pictures at a time, without picture `out`.
    `shared` splits every batch over the four."""

    def step(state, key):
        flat, mean, square, t = state
        some, t = jax.random.randint(key, (BATCH,), 0, FEW), t + 1
        some = some.reshape(4, -1)[jax.lax.axis_index("all")] if shared else some
        x, y, kept = few_x[some], few_y[some], some != out
        slope = jax.grad(lambda f: (net_loss(f, x, y) * kept).mean())(flat)
        slope = (jax.lax.pmean(slope, "all") if shared else slope) + WEAK * flat
        mean, square = 0.9 * mean + 0.1 * slope, 0.999 * square + 0.001 * slope**2
        move = mean / (1 - 0.9**t) / (jnp.sqrt(square / (1 - 0.999**t)) + 1e-8)
        return (flat - size * move, mean, square, t), None

    return step


def first_state(flat):
    return flat, jnp.zeros(COUNT), jnp.zeros(COUNT), 0.0


def learn_together(_, flat, size, seed):
    keys = jax.random.split(jax.random.PRNGKey(seed), 2000)
    return jax.lax.scan(adam_step(size, shared=True), first_state(flat), keys)[0][0]


# Learn: Adam with ever smaller steps, then a slower method that looks at every picture.
rng = np.random.default_rng(0)
net = [
    np.concatenate([(rng.normal(0, np.sqrt(2 / (a + b)), a * b)), np.zeros(b)]) for a, b in SHAPES
]
net = jnp.asarray(np.concatenate(net), jnp.float32)
together = jax.pmap(learn_together, "all", in_axes=(0, None, None, None))
for turn, size in enumerate((0.003, 0.002, 0.001)):
    net = together(jnp.arange(4), net, size, turn)[0]
for _ in range(5):
    # Stretched so that the loss bends about as much in every direction, it is easier to go down.
    lower = np.linalg.cholesky(bend_of(net) + 0.001 * np.eye(COUNT))
    stretch = np.linalg.inv(lower).T

    def stretched(move, at=net, stretch=stretch):
        height, slope = height_and_slope(at + jnp.asarray(stretch @ move, jnp.float32))
        return height, stretch.T @ slope

    lowest = minimize(
        stretched, np.zeros(COUNT), jac=True, method="L-BFGS-B", options={"maxiter": 40}
    )
    net = net + jnp.asarray(stretch @ lowest.x, jnp.float32)

test_x = jnp.array(new_x.reshape(-1, 28, 28, 1) / 255, jnp.float32)
net_missed = np.flatnonzero(np.asarray(scores_of(net, test_x).argmax(axis=1)) != new_y)
net_state = {
    "numbers to learn": COUNT,
    "wrong on new, %": 100 * len(net_missed) / len(new_y),
    "loss": height_and_slope(net)[0],
    "largest slope": abs(height_and_slope(net)[1]).max(),
}

# Predict, with 0.01 added to the Hessian as in the paper.
net_asked = np.random.default_rng(0).choice(net_missed, 3, replace=False)
ask_x, ask_y = test_x[net_asked], jnp.array(new_y[net_asked])
one_slope = jax.vmap(jax.grad(lambda f, x, y: net_loss(f, x[None], y[None])[0]), (None, 0, 0))
own = np.concatenate([one_slope(net, p, q) for p, q in zip(*CHUNKS, strict=True)])
asked_slopes = np.asarray(one_slope(net, ask_x, ask_y), float)
net_said = own @ np.linalg.solve(bend_of(net) + 0.01 * np.eye(COUNT), asked_slopes.T) / FEW
net_most = np.argsort(-abs(net_said), axis=0)[:EACH]

# Learn on without each picture, on the same batches every time. FEW stands for none left out.
taken = np.unique(np.append(net_most, FEW))


def learn_on(out):
    """The loss on the asked digits after every 250 more steps."""

    def some_steps(state, keys):
        state = jax.lax.scan(adam_step(0.0003, out), state, keys)[0]
        return state, net_loss(state[0], ask_x, ask_y)

    keys = jax.random.split(jax.random.PRNGKey(99), 1000).reshape(4, 250, -1)
    return jax.lax.scan(some_steps, first_state(net), keys)[1]


four_at_once = jax.pmap(learn_on)
fours = np.resize(taken, (-(-len(taken) // 4), 4))
after = np.concatenate([four_at_once(four) for four in fours])[: len(taken)]
net_removed = pd.DataFrame(
    [
        {
            "new digit": new,
            "more steps": 250 * (turn + 1),
            "taken out": out,
            "predicted": net_said[out, n],
            "actual": after[taken == out, turn, n].item() - after[taken == FEW, turn, n].item(),
        }
        for turn in range(4)
        for n, new in enumerate(net_asked)
        for out in net_most[:, n]
    ]
)
net_steps = [fits(rows).assign(more=n) for n, rows in net_removed.groupby("more steps")]
net_steps = pd.concat(net_steps).pivot(index="more", columns="new digit", values="r")
net_steps.rename_axis("more steps").reset_index().round(2)
```

**Output**

| more steps | 4065 | 4943 | 7434 |
| --- | --- | --- | --- |
| 250 | 0.86 | 0.6 | 0.55 |
| 500 | 0.82 | 0.89 | 0.87 |
| 750 | 0.87 | 0.9 | 0.9 |
| 1000 | 0.91 | 0.93 | 0.91 |

## Predicted, and what happened

<sub>**kind** python</sub>

```python
# @name Predicted, and what happened
import matplotlib.pyplot as plt

plt.style.use("strata")


def against(ax, said, actual, title):
    reach = 1.1 * max(abs(said).max(), abs(actual).max())
    ax.plot([-reach, reach], [-reach, reach], color="0.75", lw=1, zorder=0)
    ax.scatter(actual, said, s=12, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("what happened to the loss")


def draw_removed(ten_rows, net_rows):
    fig, (one, two, three) = plt.subplots(1, 3, figsize=(12, 4))
    against(one, ten_rows["predicted"], ten_rows["actual"], "Softmax")
    against(two, ten_rows["quick, 10 repeats"], ten_rows["actual"], "Softmax, the quick way")
    against(three, net_rows["predicted"], net_rows["actual"], "Convolutional network")
    one.set_ylabel("what the formula says")
    fig.tight_layout()
    return fig


draw_removed(removed, net_removed[net_removed["more steps"] == 1000])
```

![cell output](results/1.png)

## Would something simpler do?

Pictures that look like the new one might seem the obvious ones to blame. The paper says that this
misses two things. A picture the model is unsure about pulls harder, which is what its loss says,
and some directions are held more firmly than others, which is what the Hessian says. Here each is
left out in turn, telling 1s from 7s, for 20 new digits, against really taking out each of the
13,007 pictures.

## Which parts of the formula matter?

<sub>**kind** python</sub>

```python
# @name Which parts of the formula matter?
from scipy.special import expit


class Two:
    """Tell two kinds apart, `y` being -1 or 1, with logistic regression."""

    def __init__(self, x, y, decay=DECAY):
        self.x, self.y, self.decay = x, y, decay
        self.weights = np.zeros(x.shape[1])
        for _ in range(100):
            self.wrong = expit(-y * (x @ self.weights))  # the chance of the wrong answer
            slope = -(x.T @ (y * self.wrong)) / len(y) + self.decay * self.weights
            much = self.wrong * (1 - self.wrong)
            hessian = (x * much[:, None]).T @ x / len(y) + self.decay * np.eye(x.shape[1])
            if abs(slope).max() < 1e-13:
                break
            self.weights = self.weights - np.linalg.solve(hessian, slope)
        self.hessian = hessian

    def without_each(self, together=500):
        """The weights learned without the first picture, without the second, and so on."""
        inverse, out = np.linalg.inv(self.hessian), []
        for at in range(0, len(self.y), together):
            some = np.arange(at, min(at + together, len(self.y)))
            stack = np.repeat(self.weights[:, None], len(some), axis=1)
            for _ in range(50):
                wrong = self.y[:, None] * expit(-self.y[:, None] * (self.x @ stack))
                wrong[some, np.arange(len(some))] = 0
                slopes = -(self.x.T @ wrong) / len(self.y) + self.decay * stack
                if abs(slopes).max() < 1e-9:
                    break
                stack = stack - inverse @ slopes
            out.append(stack)
        return np.concatenate(out, axis=1)


def ones_and_sevens(pictures, answers):
    some = np.isin(answers, (1, 7))
    return pictures[some], np.where(answers[some] == 7, 1.0, -1.0)


pair_x, pair_y = ones_and_sevens(x, learn_y)
pair_new_x, pair_new_y = ones_and_sevens(x_new, new_y)
pair = Two(pair_x, pair_y)
pair_again = pair.without_each()
WAYS = {
    "all of it": (True, True),
    "without the loss": (False, True),
    "without the Hessian": (True, False),
    "closeness alone": (False, False),
}
parts = []
for new in np.random.default_rng(0).choice(len(pair_new_y), 20, replace=False):
    a, b = pair_new_x[new], pair_new_y[new]
    off = expit(-b * (a @ pair.weights))
    actual = np.logaddexp(0, -b * (a @ pair_again)) - np.logaddexp(0, -b * (a @ pair.weights))
    for way, (with_loss, with_hessian) in WAYS.items():
        direction = np.linalg.solve(pair.hessian, a) if with_hessian else a
        said = b * pair_y * off * (pair_x @ direction) * (pair.wrong if with_loss else 1)
        parts.append({"new digit": new, "formula": way, "r": np.corrcoef(said, actual)[0, 1]})
parts = pd.DataFrame(parts)
parts.groupby("formula", sort=False)["r"].agg(["mean", "min", "max"]).reset_index().round(3)
```

**Output**

| formula | mean | min | max |
| --- | --- | --- | --- |
| all of it | 1 | 1 | 1 |
| without the loss | 0.267 | 0.086 | 0.408 |
| without the Hessian | 0.543 | 0.395 | 0.679 |
| closeness alone | 0.17 | 0.072 | 0.244 |

### A loss with a corner

A support vector machine does not care about a picture that is far enough on the right side, and
starts to care at once when it is not. A loss with such a corner has no second derivative there, so
the formula breaks down. The paper rounds the corner a little, for the formula only. The machine
still learns with the corner.

## A loss with a corner in it

<sub>**kind** python</sub>

```python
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
```

**Output**

| rounded by | r | largest predicted | largest actual |
| --- | --- | --- | --- |
| 0 | 0.46 | 0.554 | 0.071 |
| 0.001 | 0.972 | 0.05 | 0.071 |
| 0.01 | 0.951 | 0.046 | 0.071 |
| 0.1 | 0.891 | 0.064 | 0.071 |

## Four children among twenty thousand

The paper's first use for this is to find out why a model fails on some people. It teaches a model
which patients with diabetes will be back in hospital within 30 days, and leaves only four children
among the 20,000 it learns from, three of whom came back. The model then expects nearly every other
child to come back too. Which patients made it think so?

The data has 101,766 stays in 130 hospitals in the United States, 161 of them by children under ten.
The paper drew its 20,000 first, and had 24 children in them. Here the 20,000 are drawn around the
four, and all the other children are new ones to ask about.

One choice matters. The model sees 159 columns, and most of them are a 1 or a 0, such as whether
this is a child. Here every column is brought to the same spread first, which makes the 1 of
something rare into a large number. The paper does not say what it did, so the table also shows
those columns left as 1 and 0, with the weights held back as firmly, and 10 and 100 times less.

## Four children in twenty thousand patients

<sub>**kind** python</sub>

```python
# @name Four children in twenty thousand patients
# @fetch patients_file https://huggingface.co/datasets/edithatogo/uci-diabetes-130-us-hospitals/resolve/3fb7f71669f644b0e6bbd2a8069517e0c373c4bf/data/encounters.parquet
patients = pd.read_parquet(patients_file)
back_soon = patients["readmitted"].astype(str).to_numpy() == "<30"
# Diagnoses, payers and specialties have hundreds of values each, and are left out.
NUMBERS = [name for name in patients if name.startswith(("time_", "num_", "number_"))]
KINDS = ["race", "gender", "age", "admission_type_id", "discharge_disposition_id"]
KINDS += ["admission_source_id", "max_glu_serum", "A1Cresult"]
KINDS += [*patients.loc[:, "metformin":"diabetesMed"]]
told = pd.concat(
    [
        patients[NUMBERS].astype(float),
        pd.get_dummies(patients[KINDS].astype(str), prefix_sep=": ", dtype=float),
    ],
    axis=1,
)
told = told.loc[:, told.std() > 0]


def mismatch(group, same_size=True, decay=DECAY, seed=0, size=20000):
    """Learn from as many patients who came back within 30 days as who did not. Of one group, keep
    three who did and one who did not, so that the model gets the rest of the group wrong. Which
    patients does the formula blame for that? `same_size` brings every column to the same spread."""
    rng = np.random.default_rng(seed)
    group, others = np.flatnonzero(group), np.flatnonzero(~group)
    back, stayed = (group[back_soon[group] == b] for b in (True, False))
    kept = np.concatenate([rng.permutation(back)[:3], rng.permutation(stayed)[:1]])
    half = (size - 4) // 2
    rest = [rng.permutation(others[back_soon[others] == b])[:half] for b in (True, False)]
    learn = np.concatenate([kept, *rest])
    middle, spread = told.iloc[learn].mean(), told.iloc[learn].std().replace(0, 1)
    if not same_size:
        spread[~spread.index.isin(NUMBERS)] = 1
        middle[~middle.index.isin(NUMBERS)] = 0
    ready = np.c_[(told - middle) / spread, np.ones(len(told))]
    model = Two(ready[learn], np.where(back_soon[learn], 1.0, -1.0), decay)
    new = np.setdiff1d(stayed, kept)
    misled = new[ready[new] @ model.weights > 0]
    if not len(misled):
        return {"new ones": len(new), "of them wrong": 0}
    directions = np.linalg.solve(model.hessian, ready[misled].T)
    blame = abs((model.x @ directions) * model.wrong[:, None])
    four, next_most = blame[:4], blame[4:].max(axis=0)
    names = pd.Series(abs(model.weights[:-1]), told.columns)
    return {
        "new ones": len(new),
        "of them wrong": len(misled),
        "the four come first, %": 100 * (four.min(axis=0) > next_most).mean(),
        "times the next": np.median(four.mean(axis=0) / next_most),
        "least of the four, times the next": np.median(four.min(axis=0) / next_most),
        "weights": names,
    }


is_child = told["age: [0-10)"].to_numpy() == 1
as_scaled = []
for same_size, decay in ((True, DECAY), (False, DECAY), (False, DECAY / 10), (False, DECAY / 100)):
    row = mismatch(is_child, same_size, decay)
    if "weights" in row:
        row["larger weights"] = (row["weights"] > row.pop("weights")["age: [0-10)"]).sum()
    as_scaled.append({"brought to one spread": same_size, "decay": decay} | row)
children = as_scaled[0]
as_scaled = pd.DataFrame(as_scaled)
as_scaled.round(dict.fromkeys(as_scaled.columns[4:], 1))
```

**Output**

| brought to one spread | decay | new ones | of them wrong | the four come first, % | times the next | least of the four, times the next | larger weights |
| --- | --- | --- | --- | --- | --- | --- | --- |
| True | 0.01 | 157 | 156 | 99.4 | 137.7 | 67.3 | 41 |
| False | 0.01 | 157 | 0 |  |  |  |  |
| False | 0.001 | 157 | 2 | 100 | 5.4 | 3.4 | 48 |
| False | 0.0001 | 157 | 44 | 100 | 44.9 | 35.8 | 10 |

### Not only children

The same test for every other kind of patient that is about as rare as children: again three who
came back and one who did not, and everyone else as before.
There are 29 such groups, named here as the data codes them. The table has the ten where the four
stand out the least.

## The same for other groups

<sub>**kind** python</sub>

```python
# @name The same for other groups
def small_groups():
    """Every kind of patient that is about as rare as children, 100 to 1,000 of the 101,766."""
    for name in told.columns.drop(NUMBERS):
        members = told[name].to_numpy() == 1
        back = back_soon[members].sum()
        if 100 <= members.sum() <= 1000 and back >= 3 and name != "age: [0-10)":
            yield name, members


found = []
for name, members in small_groups():
    row = {"patients with": name, "in all": int(members.sum())} | mismatch(members)
    row.pop("weights", None)
    found.append(row)
found = pd.DataFrame(found)
# The ten where the four stand out the least.
found.nsmallest(10, "times the next").round(1)
```

**Output**

| patients with | in all | new ones | of them wrong | the four come first, % | times the next | least of the four, times the next |
| --- | --- | --- | --- | --- | --- | --- |
| glyburide: Up | 812 | 726 | 715 | 99.9 | 12.2 | 5.3 |
| glipizide: Up | 770 | 670 | 664 | 99.4 | 13.5 | 9 |
| admission_source_id: 20 | 161 | 138 | 113 | 99.1 | 19.8 | 6.7 |
| discharge_disposition_id: 8 | 108 | 92 | 92 | 100 | 23.4 | 5.9 |
| age: [10-20) | 691 | 650 | 624 | 100 | 36.1 | 19.5 |
| acarbose: Steady | 295 | 269 | 268 | 99.6 | 39.7 | 25.8 |
| admission_source_id: 3 | 187 | 157 | 154 | 99.4 | 41 | 24.7 |
| discharge_disposition_id: 4 | 815 | 710 | 709 | 99.7 | 45.3 | 30.7 |
| repaglinide: Up | 110 | 89 | 84 | 98.8 | 45.5 | 18.9 |
| glimepiride: Down | 194 | 168 | 154 | 98.1 | 45.6 | 7.8 |

## Finding wrong labels

People label mail as spam or not, and make mistakes. Which ones should somebody look at again? The
usual answer is the ones the model finds hardest, those with the largest loss. The paper's answer is
the ones with the most influence on their own loss: how much worse would the model do on this very
mail, had it not learned from it?

A tenth of the labels are turned round. Then a part of the mail is looked at, wrong labels are put
right, and the model learns again. The mail is one Enron employee's, as in the paper, split anew
into 4,138 to learn from and 1,034 new.

For this model the formula has a short form. With $p$ the chance the model gives the wrong answer
for a mail, and $h$ how hard that mail pulls on its own prediction, between 0 and 1, its influence
on itself goes as $h \cdot p / (1 - p)$.

## Mail with some of its labels wrong

<sub>**kind** python</sub>

```python
# @name Mail with some of its labels wrong
# @fetch mail_file https://huggingface.co/datasets/SetFit/enron_spam/resolve/1916f66c89d52221ae33eb57d44498b4f3a5df22/enron_spam_data.csv
# @timeout 3600
from scipy.special import expit
from sklearn.feature_extraction.text import CountVectorizer
from threadpoolctl import threadpool_limits

mail = pd.read_csv(mail_file).fillna("")
# Six people's mailboxes follow each other, each with its good mail first.
spam = (mail["Spam/Ham"] == "spam").to_numpy()
starts = [0, *np.flatnonzero(spam[:-1] & ~spam[1:]) + 1, len(mail)]


class Mail:
    """One mailbox, a fifth of it kept as new mail. A mail is how often it has each word."""

    def __init__(self, box, seed=0):
        some = slice(starts[box], starts[box + 1])
        order = np.random.default_rng(seed).permutation(starts[box + 1] - starts[box])
        cut = round(0.8 * len(order))
        texts = (mail["Subject"] + " " + mail["Message"])[some].to_numpy()[order]
        self.labels = np.where(spam[some], 1.0, -1.0)[order]
        words = CountVectorizer().fit(texts[:cut])
        self.size, self.counts = cut, words.transform(texts).astype(float)

    def learn(self, labels, decay):
        """Logistic regression: the weight of every word."""
        x = self.counts[: self.size]

        def loss(weights):
            margin = labels * (x @ weights)
            value = np.logaddexp(0, -margin).mean() + decay / 2 * weights @ weights
            slope = -(labels * expit(-margin)) @ x / self.size + decay * weights
            return value, slope

        options = {"maxiter": 5000, "maxcor": 20, "ftol": 1e-12, "gtol": 1e-8}
        start = np.zeros(x.shape[1])
        # With words this rare, several threads only wait for each other.
        with threadpool_limits(1):
            return minimize(loss, start, jac=True, method="L-BFGS-B", options=options).x

    def right(self, weights):
        """The share of new mail it tells right, in %."""
        said = self.counts[self.size :] @ weights
        return 100 * np.mean((said > 0) == (self.labels[self.size :] > 0))

    def pull(self, wrong, decay):
        """How hard each mail pulls on the fit, 0 to 1. With far more words than mails, the
        inverse Hessian is quicker to work out by mail."""
        root = np.sqrt(wrong * (1 - wrong))[:, None]
        mine = self.counts[: self.size].multiply(root).tocsr()
        table = (mine @ mine.T).toarray() + decay * self.size * np.eye(self.size)
        return 1 - decay * self.size * np.diag(np.linalg.inv(table))


def order_by(way, box, labels, weights, decay, seed):
    """Which mail to look at first."""
    margin = labels * (box.counts[: box.size] @ weights)
    if way == "at random":
        return np.random.default_rng(seed).permutation(box.size)
    if way == "loss":
        return np.argsort(margin)
    # A mail's influence on its own loss: the odds that its label is wrong, times its pull.
    return np.argsort(-np.exp(-margin) * box.pull(expit(-margin), decay))


def repair(box, decay, seed, checked=(0.1,), ways=("influence", "loss", "at random")):
    """Turn a tenth of the labels round, look at some of the mail, and put right what was wrong."""
    n = box.size
    turned = np.random.default_rng(seed).choice(n, n // 10, replace=False)
    labels = box.labels[:n].copy()
    labels[turned] *= -1
    weights = box.learn(labels, decay)
    rows = [{"way": "none", "checked, %": 0.0, "found, %": 0.0, "right, %": box.right(weights)}]
    for way in ways:
        order = order_by(way, box, labels, weights, decay, seed)
        for share in checked:
            some = order[: round(share * n)]
            better = labels.copy()
            better[some] = box.labels[some]
            rows.append(
                {
                    "way": way,
                    "checked, %": 100 * share,
                    "found, %": 100 * np.isin(turned, some).mean(),
                    "right, %": box.right(box.learn(better, decay)),
                }
            )
    return [row | {"decay": decay, "seed": seed} for row in rows]
```

### How much checking pays

The paper does not say how strongly it held the weights back (the weight decay), and it matters.
The table tries five strengths. The one kept is the one whose two scores, with all labels right and
with a tenth turned round, come closest to the paper's 97.6 and 88.8%.

## Which mail to look at first

<sub>**kind** python</sub>

```python
# @name Which mail to look at first
# @timeout 3600
DECAYS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
first_box = Mail(0)
# The paper does not say how strongly it held the weights back. Take what gives its two scores,
# 97.6% right with all labels right and 88.8% with a tenth of them turned round.
settings = []
for decay in DECAYS:
    clean = first_box.right(first_box.learn(first_box.labels[: first_box.size], decay))
    turned = np.mean([repair(first_box, decay, n, ways=())[0]["right, %"] for n in range(3)])
    settings.append({"decay": decay, "all labels right": clean, "a tenth turned round": turned})
settings = pd.DataFrame(settings)
far = abs(settings["all labels right"] - 97.6) + abs(settings["a tenth turned round"] - 88.8)
PAPER_DECAY = settings["decay"][far.idxmin()]
repairs = pd.DataFrame(
    [
        row
        for n in range(10)
        for row in repair(first_box, PAPER_DECAY, n, checked=(0.05, 0.1, 0.2, 0.3))
    ]
)
settings.round({"all labels right": 1, "a tenth turned round": 1})
```

**Output**

| decay | all labels right | a tenth turned round |
| --- | --- | --- |
| 1e-05 | 97.5 | 87.1 |
| 0.0001 | 97.8 | 89.7 |
| 0.001 | 97.9 | 93.4 |
| 0.01 | 97.4 | 95.7 |
| 0.1 | 94.9 | 95.4 |

## Labels put right, mail by mail

<sub>**kind** python</sub>

```python
# @name Labels put right, mail by mail
import matplotlib.pyplot as plt

plt.style.use("strata")
COLORS = {"influence": "C0", "loss": "C1", "at random": "C2"}


def draw_repairs(rows):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    start = rows[rows["way"] == "none"]["right, %"].mean()
    for way, color in COLORS.items():
        mean = rows[rows["way"] == way].groupby("checked, %")[["found, %", "right, %"]].mean()
        left.plot([0, *mean.index], [0, *mean["found, %"]], color=color, marker="o", label=way)
        right.plot([0, *mean.index], [start, *mean["right, %"]], color=color, marker="o", label=way)
    left.set_title("Wrong labels found, %")
    right.set_title("New mail told right, %")
    for ax in (left, right):
        ax.set_xlabel("mail checked, %")
        ax.legend()
    fig.tight_layout()
    return fig


draw_repairs(repairs)
```

![cell output](results/2.png)

### Does it depend on the setting?

The same with all five strengths, for that mailbox and for another employee's, where 10% of the mail
is looked at each time.

## The same, held back more or less, and in another mailbox

<sub>**kind** python</sub>

```python
# @name The same, held back more or less, and in another mailbox
# @timeout 3600
other = [
    row | {"mailbox": name}
    for name, box in (("the paper's", first_box), ("another", Mail(1)))
    for decay in DECAYS
    for n in range(3)
    for row in repair(box, decay, n, ways=("influence", "loss"))
]
other = pd.DataFrame(other)
other_table = other.pivot_table(
    index=["mailbox", "decay"], columns="way", values=["found, %", "right, %"], sort=False
)
other_table.columns = [f"{what} by {way}" for what, way in other_table.columns]
other_table.round(1).reset_index()
```

**Output**

| mailbox | decay | found, % by none | found, % by influence | found, % by loss | right, % by none | right, % by influence | right, % by loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the paper's | 1e-05 | 0 | 45.4 | 39.9 | 87.1 | 92.2 | 91.9 |
| the paper's | 0.0001 | 0 | 54.7 | 45.7 | 89.7 | 93.6 | 92.9 |
| the paper's | 0.001 | 0 | 72.6 | 60 | 93.4 | 96 | 94.8 |
| the paper's | 0.01 | 0 | 76.5 | 78.9 | 95.7 | 97.3 | 96.4 |
| the paper's | 0.1 | 0 | 59.2 | 87.7 | 95.4 | 94.9 | 94.5 |
| another | 1e-05 | 0 | 48.7 | 44.4 | 88.6 | 94 | 93.6 |
| another | 0.0001 | 0 | 56.7 | 48.8 | 90.3 | 94.8 | 94.4 |
| another | 0.001 | 0 | 75.2 | 62.6 | 93.2 | 97.3 | 95.9 |
| another | 0.01 | 0 | 83.2 | 83.9 | 96.5 | 98.7 | 97.9 |
| another | 0.1 | 0 | 68.7 | 92.3 | 97.8 | 98.4 | 98.2 |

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


def span(values, digits=2):
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


exact_fit = fits(removed)
quick_fit = fits(removed, "quick, 10 repeats")
one_fit = fits(removed, "quick, 1 repeat")
shared_top = []
for _, some in removed.groupby("new digit"):
    top, quick_top = (
        set(abs(some[c]).nlargest(50).index) for c in ("predicted", "quick, 1 repeat")
    )
    shared_top.append(2 * len(top & quick_top))
net_fit = fits(net_removed[net_removed["more steps"] == 1000])
hinge_r = hinged_r.set_index("rounded by")["r"]
part_r = parts.pivot(index="new digit", columns="formula", values="r").mean()
at_ten = (
    repairs[np.isclose(repairs["checked, %"], 10)].groupby("way")[["found, %", "right, %"]].mean()
)
found_by, right_by = at_ten["found, %"], at_ten["right, %"]

claims = pd.DataFrame(
    [
        (
            "Softmax: the formula matches learning again without a picture (its figure 2)",
            f"correlation {span(exact_fit['r'], 4)}, slope {span(exact_fit['slope'])}",
            word([*(exact_fit["r"] >= 0.95), *exact_fit["slope"].between(0.8, 1.25)]),
        ),
        (
            "So does a quick guess, 10 repeats of 5,000 steps that see one picture each",
            f"correlation {span(quick_fit['r'], 3)}",
            word(quick_fit["r"] >= 0.95),
        ),
        (
            "One repeat is noisier, but still finds the pictures that matter most",
            f"correlation {span(one_fit['r'])}; {span(shared_top, 0)}% of the first 50 the same",
            word([min(shared_top) >= 50]),
        ),
        (
            "A convolutional network, not at its lowest point: correlation 0.86",
            f"{net_fit['r'].mean():.2f} on average, {span(net_fit['r'])}",
            word([net_fit["r"].mean() >= 0.75]),
        ),
        (
            "A loss with a corner: useless as it is, correlation 0.95 rounded by 0.001",
            f"{hinge_r[0]:.2f} as it is, "
            + ", ".join(f"{hinge_r[s]:.2f} by {s:g}" for s in (0.001, 0.01, 0.1)),
            word([hinge_r[0.001] >= 0.85 and hinge_r[0.001] > hinge_r[0]]),
        ),
        (
            "Without the loss or without the Hessian the formula misses what matters",
            ", ".join(f"{way} {r:.2f}" for way, r in part_r.sort_values(ascending=False).items()),
            word(part_r["all of it"] >= part_r.drop("all of it") + 0.05),
        ),
        (
            "Four children among 20,000 patients come first, 30 to 40 times ahead of the next",
            f"first for {children['the four come first, %']:.0f}% of the misled children, "
            f"{children['times the next']:.0f} times the next",
            word([children["the four come first, %"] >= 50 and children["times the next"] >= 10]),
        ),
        (
            "The model's weights do not show it: 14 of 127 are larger than the one for children",
            f"{children['larger weights']} of {told.shape[1]} are larger",
            word([children["larger weights"] >= 4]),
        ),
        (
            "Wrong labels: checking 10% of the mail finds 62% of them by influence, 51% by loss",
            f"{found_by['influence']:.0f}% and {found_by['loss']:.0f}%",
            word([found_by["influence"] >= found_by["loss"] + 5]),
        ),
        (
            "Putting those right tells more new mail right: 95.5 against 93.2%",
            f"{right_by['influence']:.1f} against {right_by['loss']:.1f}%",
            word([right_by["influence"] > right_by["loss"]]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| Softmax: the formula matches learning again without a picture (its figure 2) | correlation 1.0000 to 1.0000, slope 1.00 to 1.01 | holds |
| So does a quick guess, 10 repeats of 5,000 steps that see one picture each | correlation 0.994 to 0.998 | holds |
| One repeat is noisier, but still finds the pictures that matter most | correlation 0.97 to 0.99; 86 to 96% of the first 50 the same | holds |
| A convolutional network, not at its lowest point: correlation 0.86 | 0.91 on average, 0.91 to 0.93 | holds |
| A loss with a corner: useless as it is, correlation 0.95 rounded by 0.001 | 0.46 as it is, 0.97 by 0.001, 0.95 by 0.01, 0.89 by 0.1 | holds |
| Without the loss or without the Hessian the formula misses what matters | all of it 1.00, without the Hessian 0.54, without the loss 0.27, closeness alone 0.17 | holds |
| Four children among 20,000 patients come first, 30 to 40 times ahead of the next | first for 99% of the misled children, 138 times the next | holds |
| The model's weights do not show it: 14 of 127 are larger than the one for children | 41 of 159 are larger | holds |
| Wrong labels: checking 10% of the mail finds 62% of them by influence, 51% by loss | 55% and 45% | holds |
| Putting those right tells more new mail right: 95.5 against 93.2% | 94.0 against 93.1% | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. No mark was changed.
What differs from the paper, and what was settled later:

- **The network** learns for 6,000 steps and a little more, not 500,000. A second way to go on
  without a picture, with steps that look at every digit, was tried and dropped, because it was
  unstable. So was the plan to train again from a new start, which takes too long.
- **The mail** needs a setting that the paper does not give, how firmly the weights are held back.
  Some results at several settings had been seen before the way to choose it was fixed: the one that
  comes closest to the paper's own scores, before any mail is checked. The test beyond the paper was
  to be on digits with wrong labels, and is on another mailbox. The repeats are 10, not 40.
- **The patients** have 159 columns here and 127 in the paper, which does not list its own or say
  how they were scaled. The way used for the test was chosen before the result. Three others were
  tried after a code review asked, and the table under *Four children in twenty thousand patients*
  has them all.
- **The two tests on photos** need a large network trained on ImageNet.

A cell that says *not tested* is one that this notebook cannot answer.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
own = claims["verdict"]
here = claims["here"]


def ratio(way, share):
    """How much happened for each 1 that was said, over the five digits asked about."""
    some = many[(many["taken out"] == way) & np.isclose(many["share, %"], share)]
    return (some["predicted"] * some["actual"]).sum() / (some["predicted"] ** 2).sum()


tenth = {way: ratio(way, 10) for way in ("drawn at random", "the most helpful")}
first = found["the four come first, %"].fillna(0) >= 50
far_ahead = found["times the next"].fillna(0) >= 10
elsewhere = other_table.xs("another", level="mailbox")
at_paper = elsewhere.loc[PAPER_DECAY]

MAIN = [
    (
        "For a softmax classifier, it predicts what learning again without a picture would do",
        "section 4.1; its figure 2",
        (here[0], own[0]),
        (
            "a tenth of the pictures taken out, change for each 1 predicted: "
            + ", ".join(f"{way} {value:.2f}" for way, value in tenth.items()),
            word(0.8 <= value <= 1.25 for value in tenth.values()),
        ),
    ),
    (
        "A quick estimate, which does not even look at every picture, is as good",
        "sections 3 and 4.1; its figure 2",
        (here[1], own[1]),
        NOTHING,
    ),
    (
        "It stays useful for a network that is not convex and has not settled",
        "abstract; section 4.2, its figure 2",
        (here[3], own[3]),
        NOTHING,
    ),
    (
        "It works for losses without a derivative, once they are smoothed",
        "abstract; section 4.3, its figure 3",
        (here[4], own[4]),
        NOTHING,
    ),
    (
        "Being close is not enough: both the loss and the Hessian are needed",
        "section 2.3; its figure 1",
        (here[5], own[5]),
        NOTHING,
    ),
    (
        "It finds the examples behind a mismatch between old and new patients",
        "section 5.3",
        (here[6], own[6]),
        (
            f"other small groups: the four come first in {first.sum()} of {len(found)}, "
            f"10 times ahead in {(first & far_ahead).sum()}",
            word([(first & far_ahead).mean() >= 0.5]),
        ),
    ),
    (
        "It finds wrong labels better than looking at the largest losses",
        "section 5.4; its figure 6",
        (f"found: {here[8]}; new mail right: {here[9]}", word(own[[8, 9]] == "holds")),
        (
            f"another mailbox: found {at_paper['found, % by influence']:.0f} and "
            f"{at_paper['found, % by loss']:.0f}%, new mail right "
            f"{at_paper['right, % by influence']:.1f} against "
            f"{at_paper['right, % by loss']:.1f}%",
            word(
                [
                    at_paper["found, % by influence"] >= at_paper["found, % by loss"] + 5,
                    at_paper["right, % by influence"] > at_paper["right, % by loss"],
                ]
            ),
        ),
    ),
    (
        "It shows how a model works: Inception and an SVM",
        "section 5.1; its figure 4",
        NOTHING,
        NOTHING,
    ),
    (
        "Changes nobody can see to one training picture flip an answer",
        "abstract; section 5.2, its figure 5",
        NOTHING,
        NOTHING,
    ),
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
| For a softmax classifier, it predicts what learning again without a picture would do | section 4.1; its figure 2 | correlation 1.0000 to 1.0000, slope 1.00 to 1.01 | holds | a tenth of the pictures taken out, change for each 1 predicted: drawn at random 1.11, the most helpful 2.29 | in part |
| A quick estimate, which does not even look at every picture, is as good | sections 3 and 4.1; its figure 2 | correlation 0.994 to 0.998 | holds |  | not tested |
| It stays useful for a network that is not convex and has not settled | abstract; section 4.2, its figure 2 | 0.91 on average, 0.91 to 0.93 | holds |  | not tested |
| It works for losses without a derivative, once they are smoothed | abstract; section 4.3, its figure 3 | 0.46 as it is, 0.97 by 0.001, 0.95 by 0.01, 0.89 by 0.1 | holds |  | not tested |
| Being close is not enough: both the loss and the Hessian are needed | section 2.3; its figure 1 | all of it 1.00, without the Hessian 0.54, without the loss 0.27, closeness alone 0.17 | holds |  | not tested |
| It finds the examples behind a mismatch between old and new patients | section 5.3 | first for 99% of the misled children, 138 times the next | holds | other small groups: the four come first in 29 of 29, 10 times ahead in 29 | holds |
| It finds wrong labels better than looking at the largest losses | section 5.4; its figure 6 | found: 55% and 45%; new mail right: 94.0 against 93.1% | holds | another mailbox: found 57 and 49%, new mail right 94.8 against 94.4% | holds |
| It shows how a model works: Inception and an SVM | section 5.1; its figure 4 |  | not tested |  | not tested |
| Changes nobody can see to one training picture flip an answer | abstract; section 5.2, its figure 5 |  | not tested |  | not tested |

## Use it

- **Your own classifier.** `Softmax(x, y)` learns to the bottom of the loss, `slope_at` is the
  slope on one new example, and `predicted(solve(slope))` says what taking each example out would
  do. `shortcut` does it without ever writing down the Hessian, which is the way for larger models.
- **To check labels,** sort by influence when the model bends to fit every example, and by loss
  when it is held back firmly. Try holding it back first: here that alone did more than checking a
  tenth of the mail.
- **For a group of examples,** add up their guesses for the order they come in, and not for how
  much will change.
- **For a neural network, test it.** Take a few examples out and learn on before you believe the
  rest.
- **Cite the paper** for the idea: Koh and Liang, *Understanding Black-box Predictions via
  Influence Functions*, ICML 2017. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges.
[Diabetes 130-US Hospitals](https://doi.org/10.24432/C5230J) of Clore, Cios, DeShazo and Strack (CC
BY 4.0), as [copied on Hugging
Face](https://huggingface.co/datasets/edithatogo/uci-diabetes-130-us-hospitals).
[Enron-Spam](https://www2.aueb.gr/users/ion/data/enron-spam/) of Metsis, Androutsopoulos and
Paliouras, as [copied on Hugging Face](https://huggingface.co/datasets/SetFit/enron_spam).*
