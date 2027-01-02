# Hamiltonian Neural Networks, rebuilt

Sam Greydanus, Misko Dzamba and Jason Yosinski, NeurIPS 2019
([paper](https://arxiv.org/abs/1906.01563)).

A network that learns how a pendulum moves will, if left to foretell for long, let it swing higher
and higher or die away. Nothing told it that energy is kept. *Hamiltonian Neural Networks* has a
short remedy: learn one number for each state, the energy, and read every movement off that number.

This notebook writes both kinds of network in JAX and lets them foretell a spring, a pendulum, two
bodies in orbit, and a pendulum seen in pictures only.

**What came out**

- **It keeps the energy, by far.** Over a long run its error is 75 to 4,450 times smaller than that
  of a network that learns the movements directly. From pictures alone it is 28 times smaller.
- **The right energy is not the right place.** After twenty units of time both networks are equally
  far from where the spring and the pendulum really are. They keep the wrong pace.
- **Much of the drift comes from noise.** Learning from clean runs of a spring, the plain network
  keeps the energy just as well.
- **With friction it is the wrong tool.** It cannot lose energy.
- **Running backwards is nothing special.** The plain network can do it as well.

## Two ways to learn how things move

A system is a set of places $q$ and momenta $p$. To foretell it, one has to know how fast each of
them changes. A network can give those slopes **directly**. Or it can give one number, $H(q, p)$,
and the slopes follow from it, by Hamilton's equations:

$$\frac{dq}{dt} = \frac{\partial H}{\partial p}, \qquad \frac{dp}{dt} = -\frac{\partial H}{\partial q}.$$

Whatever $H$ the network comes up with, a path that follows these slopes never changes it. In nature
that number is the **energy**. This notebook adds a third network, which is told less: only that
places move with the momentum, and not that anything is kept.

They learn from short, noisy runs of a spring and of a pendulum.

## A spring and a pendulum

<sub>**kind** python</sub>

```python
# @name A spring and a pendulum
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

STARTS = 5


def spring(q, p):
    return q**2 + p**2


def pendulum(q, p):
    return 3 * (1 - np.cos(q)) + p**2


def follow(slope, state, span, steps, shown):
    """Runge and Kutta's even steps from many states at once. Keeps `shown` evenly spaced moments,
    the first among them."""
    every, size = steps // (shown - 1), span / steps
    kept = [state]
    for step in range(every * (shown - 1)):
        one = slope(state)
        two = slope(state + size / 2 * one)
        three = slope(state + size / 2 * two)
        four = slope(state + size * three)
        state = state + size / 6 * (one + 2 * two + 2 * three + four)
        if (step + 1) % every == 0:
            kept.append(state)
    return np.stack(kept, 1)


TRUE_SLOPES = {
    "spring": lambda s: np.stack([2 * s[..., 1], -2 * s[..., 0]], -1),
    "pendulum": lambda s: np.stack([2 * s[..., 1], -3 * np.sin(s[..., 0])], -1),
}
ENERGY = {"spring": spring, "pendulum": pendulum}
LEAST, MOST = {"spring": 0.1, "pendulum": 1.3}, {"spring": 1.0, "pendulum": 2.3}
MOMENTS = {"spring": 30, "pendulum": 45}


def some_starts(rng, system, many):
    """Places and momenta in any direction from rest, at a distance the authors drew theirs from."""
    way = rng.uniform(-1, 1, (many, 2))
    far = rng.uniform(LEAST[system], MOST[system], (many, 1))
    return way / np.linalg.norm(way, axis=1, keepdims=True) * far


def watched(rng, system, noise=0.1, runs=50):
    """Half the runs to learn from and half to test on: noisy states with their exact slopes."""
    seen = MOMENTS[system]
    states = follow(TRUE_SLOPES[system], some_starts(rng, system, runs), 3.0, 20 * (seen - 1), seen)
    slopes = TRUE_SLOPES[system](states)
    noisy = states + noise * rng.standard_normal(states.shape)
    half = runs // 2
    return [
        x[part].reshape(-1, 2) for part in (slice(half), slice(half, None)) for x in (noisy, slopes)
    ]


data = {
    system: [
        np.stack(x)
        for x in zip(*(watched(np.random.default_rng(s), system) for s in range(STARTS)))
    ]
    for system in ENERGY
}
pd.DataFrame(
    [
        {
            "system": system,
            "runs to learn from": 25,
            "moments in each": MOMENTS[system],
            "states": x.shape[1],
        }
        for system, (x, *_) in data.items()
    ]
)
```

**Output**

| system | runs to learn from | moments in each | states |
| --- | --- | --- | --- |
| spring | 25 | 30 | 750 |
| pendulum | 25 | 45 | 1125 |

## Three networks for the same slopes

<sub>**kind** python</sub>

```python
# @name Three networks for the same slopes
WIDTH = 200
KINDS = ("direct", "Hamiltonian", "acceleration")


def turned(key, a, b):
    """A weight matrix that only turns and mirrors, which the authors start from."""
    return jax.random.orthogonal(key, max(a, b))[:a, :b]


def layer(key, a, b):
    """Shifts are drawn as PyTorch draws them, which is what the authors used."""
    first, second = jax.random.split(key)
    return turned(first, a, b), jax.random.uniform(second, (b,), minval=-1, maxval=1) / a**0.5


def fresh(key, ins, outs):
    keys = jax.random.split(key, 3)
    return {
        "in": layer(keys[0], ins, WIDTH),
        "mid": layer(keys[1], WIDTH, WIDTH),
        "out": turned(keys[2], WIDTH, outs),
        "per momentum": jnp.ones(()),
    }


def through(net, x):
    x = jnp.tanh(x @ net["in"][0] + net["in"][1])
    x = jnp.tanh(x @ net["mid"][0] + net["mid"][1])
    return x @ net["out"]


def outs_of(kind, size):
    return {"direct": size, "Hamiltonian": 1, "acceleration": size // 2}[kind]


def slopes_by(kind, net, state):
    """How fast each place and momentum changes. The first half of a state are places."""
    if kind == "direct":
        return through(net, state)
    half = state.shape[-1] // 2
    if kind == "acceleration":
        return jnp.concatenate([net["per momentum"] * state[..., half:], through(net, state)], -1)
    rise = jax.grad(lambda s: through(net, s).sum())(state)
    return jnp.concatenate([rise[..., half:], -rise[..., :half]], -1)


def off(kind, net, x, slopes):
    return ((slopes_by(kind, net, x) - slopes) ** 2).mean()


def learn(kind, key, x, slopes, steps, batch=None, decay=0.0, rate=1e-3):
    """Adam, on all the states at once or on a few drawn anew at each step."""
    start, draws = jax.random.split(key)
    net = fresh(start, x.shape[-1], outs_of(kind, x.shape[-1]))
    still = jax.tree.map(jnp.zeros_like, net)

    def one(state, t):
        net, mean, square = state
        some = slice(None)
        if batch:
            some = jax.random.randint(jax.random.fold_in(draws, t), (batch,), 0, len(x))
        loss, slope = jax.value_and_grad(lambda n: off(kind, n, x[some], slopes[some]))(net)
        slope = jax.tree.map(lambda g, w: g + decay * w, slope, net)
        mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
        square = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, square, slope)
        now = rate * jnp.sqrt(1 - 0.999 ** (t + 1)) / (1 - 0.9 ** (t + 1))
        net = jax.tree.map(lambda w, m, v: w - now * m / (jnp.sqrt(v) + 1e-8), net, mean, square)
        return (net, mean, square), loss

    (net, _, _), losses = jax.lax.scan(one, (net, still, still), jnp.arange(steps))
    return net, losses


def single(tree):
    return jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), tree)


def learn_all(kind, x, slopes, *settings):
    """The same network from several starts, each on data of its own."""
    keys = jax.random.split(jax.random.key(1), len(x))
    return jax.jit(jax.vmap(lambda key, a, b: learn(kind, key, a, b, *settings)))(
        keys, single(x), single(slopes)
    )
```

## Learn the spring and the pendulum

<sub>**kind** python</sub>

```python
# @name Learn the spring and the pendulum
# @timeout 1800
STEPS = 2000
nets, loss_rows = {}, []
for system, (x, slopes, x_test, slopes_test) in data.items():
    for kind in KINDS:
        net, losses = learn_all(kind, x, slopes, STEPS, None, 1e-4)
        nets[system, kind] = net
        at_end = [
            jax.vmap(lambda n, a, b: off(kind, n, a, b))(net, a, b)
            for a, b in ((x, slopes), (x_test, slopes_test))
        ]
        for start in range(STARTS):
            loss_rows.append(
                {
                    "system": system,
                    "network": kind,
                    "start": start,
                    "loss": float(at_end[0][start]),
                    "test loss": float(at_end[1][start]),
                    "halfway": float(losses[start, STEPS // 2]),
                }
            )
loss_table = pd.DataFrame(loss_rows)
loss_table.groupby(["system", "network"], sort=False).mean().drop(columns="start").reset_index()
```

**Output**

| system | network | loss | test loss | halfway |
| --- | --- | --- | --- | --- |
| spring | direct | 0.03761 | 0.03786 | 0.0378 |
| spring | Hamiltonian | 0.03707 | 0.03745 | 0.03748 |
| spring | acceleration | 0.03795 | 0.03777 | 0.04156 |
| pendulum | direct | 0.03261 | 0.03418 | 0.033 |
| pendulum | Hamiltonian | 0.03266 | 0.03444 | 0.03291 |
| pendulum | acceleration | 0.03423 | 0.03497 | 0.08328 |

## Let them run

The networks saw 3 units of time. Now they have to foretell 20, each step from the one before.

The states they learned from are noisy, and that makes every learned slope a little too small. So,
as the authors do, all the learned runs go on for 9% longer, and the moments are matched up. Since
that may be too much or too little, the last column gives each network the best of five paces.

## Follow them for a long time

<sub>**kind** python</sub>

```python
# @name Follow them for a long time
SPAN, RUNS = 20.0, 15
STRETCH = 1.09  # the authors' remedy: noise on the inputs makes every learned slope too small


def run(kind, net, state, span, steps, shown):
    """Where the learned slopes lead from some states, at evenly spaced moments."""
    every, size = steps // (shown - 1), span / steps
    look = lambda s: slopes_by(kind, net, s)

    def one(state, _):
        a = look(state)
        b = look(state + size / 2 * a)
        c = look(state + size / 2 * b)
        d = look(state + size * c)
        return state + size / 6 * (a + 2 * b + 2 * c + d), None

    def stretch(state, _):
        state, _ = jax.lax.scan(one, state, None, every)
        return state, state

    _, path = jax.lax.scan(stretch, state, None, shown - 1)
    return jnp.concatenate([state[None], path]).swapaxes(0, 1)


def run_all(kind, nets, state, *settings):
    """In double precision, for every start of a network."""
    with jax.enable_x64(True):
        exact = jax.tree.map(lambda x: jnp.asarray(np.asarray(x), jnp.float64), nets)
        go = jax.jit(
            jax.vmap(lambda net: run(kind, net, jnp.asarray(state, jnp.float64), *settings))
        )
        return np.asarray(go(exact))


PACES = (1.0, 1.03, 1.06, STRETCH, 1.12)
paths, run_rows = {}, []
for system, energy in ENERGY.items():
    begin = some_starts(np.random.default_rng(100), system, RUNS)
    truth = follow(TRUE_SLOPES[system], begin, SPAN, 4000, 201)
    paths[system, "true"] = truth
    for kind in KINDS:
        at_pace = {
            pace: run_all(kind, nets[system, kind], begin, SPAN * pace, 4000, 201) for pace in PACES
        }
        paths[system, kind] = path = at_pace[STRETCH]
        astray = (energy(path[..., 0], path[..., 1]) - energy(truth[..., 0], truth[..., 1])) ** 2
        missed = {pace: ((p - truth)[:, :, -1] ** 2).mean((1, 2)) for pace, p in at_pace.items()}
        for start in range(STARTS):
            run_rows.append(
                {
                    "system": system,
                    "network": kind,
                    "start": start,
                    "energy off by": astray[start].mean(),
                    "place off by, at the end": missed[STRETCH][start],
                    "the same at its best pace": min(m[start] for m in missed.values()),
                }
            )
run_table = pd.DataFrame(run_rows)
run_table.groupby(["system", "network"], sort=False).mean().drop(columns="start").reset_index()
```

**Output**

| system | network | energy off by | place off by, at the end | the same at its best pace |
| --- | --- | --- | --- | --- |
| spring | direct | 0.03927 | 0.3906 | 0.06563 |
| spring | Hamiltonian | 0.0001403 | 0.3934 | 0.1529 |
| spring | acceleration | 0.01035 | 0.3154 | 0.0318 |
| pendulum | direct | 0.09194 | 4.528 | 1.533 |
| pendulum | Hamiltonian | 0.001227 | 5.583 | 0.6468 |
| pendulum | acceleration | 0.03188 | 5.354 | 0.9684 |

## Round and round

<sub>**kind** python</sub>

```python
# @name Round and round
import matplotlib.pyplot as plt

COLORS = {"true": "gray", "direct": "C1", "Hamiltonian": "C0", "acceleration": "C2"}


def draw_runs():
    """The run that begins with the most energy, and how far the energy of all runs strays."""
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), layout="constrained")
    moments = np.linspace(0, SPAN, 201)
    for (system, energy), (left, right) in zip(ENERGY.items(), axes.reshape(2, 2), strict=True):
        truth = paths[system, "true"]
        which = energy(truth[:, 0, 0], truth[:, 0, 1]).argmax()
        for name in ("true", "direct", "Hamiltonian"):
            path = truth if name == "true" else paths[system, name][0]
            left.plot(path[which, :, 0], path[which, :, 1], color=COLORS[name], lw=0.8)
        left.set(title=f"The {system}", xlabel="place", ylabel="momentum")
        for name in ("direct", "Hamiltonian"):
            path = paths[system, name]
            astray = energy(path[..., 0], path[..., 1]) - energy(truth[..., 0], truth[..., 1])
            right.plot(moments, np.sqrt((astray**2).mean((0, 1))), color=COLORS[name], label=name)
        right.set(title="Energy, off by", xlabel="time")
    axes[1].legend(loc="upper left")
    return fig


draw_runs()
```

![cell output](results/1.png)

## Two bodies

Two bodies of the same mass pull at each other and go round in near-circles. A state now has eight
numbers, and the networks see them without noise.

## Two bodies around each other

<sub>**kind** python</sub>

```python
# @name Two bodies around each other
# @timeout 3600
BODY_RUNS, BODY_MOMENTS, BODY_STEPS = 1000, 50, 10_000


def pulled(state):
    """Places (x of both, y of both), then momenta. Each body has mass 1 and so has gravity."""
    place, momentum = state[..., :4], state[..., 4:]
    apart = place[..., [1, 0, 3, 2]] - place
    far = np.sqrt((apart[..., [0]] ** 2 + apart[..., [2]] ** 2))
    return np.concatenate([momentum, apart / far**3], -1)


def energy_of_two(state):
    far = np.hypot(state[..., 0] - state[..., 1], state[..., 2] - state[..., 3])
    return (state[..., 4:] ** 2).sum(-1) / 2 - 1 / far


def nearly_circling(rng, many):
    """The second body mirrors the first. Their speed is a circle's, give or take a twentieth."""
    place = rng.uniform(0.5, 1.5, (many, 2))
    far = np.linalg.norm(place, axis=1, keepdims=True)
    speed = place[:, ::-1] * [-1, 1] / (2 * far**1.5) * (1 + 0.05 * rng.standard_normal((many, 1)))
    first = np.concatenate([place, speed], 1)
    return np.stack([first, -first], -1).reshape(many, 8)


def watch_two(start):
    begin = nearly_circling(np.random.default_rng(start), BODY_RUNS)
    return follow(pulled, begin, 20.0, 1960, BODY_MOMENTS)


watched_two = np.stack([watch_two(start) for start in range(3)])
parts = {"test": watched_two[:, :200], "learn": watched_two[:, 200:]}
parts = {name: x.reshape(3, -1, 8) for name, x in parts.items()}
body_nets, body_rows = {}, []
begin = nearly_circling(np.random.default_rng(100), RUNS)
truth = follow(pulled, begin, 25.0, 5000, 251)
body_paths = {"true": truth}
for kind in KINDS:
    net, _ = learn_all(kind, parts["learn"], pulled(parts["learn"]), BODY_STEPS, 200)
    body_nets[kind] = net
    body_paths[kind] = run_all(kind, net, begin, 25.0, 5000, 251)
    missed = {
        name: jax.vmap(lambda n, a, b: off(kind, n, a, b))(net, single(x), single(pulled(x)))
        for name, x in parts.items()
    }
    astray = (energy_of_two(body_paths[kind]) - energy_of_two(truth)) ** 2
    for start in range(3):
        body_rows.append(
            {
                "network": kind,
                "start": start,
                "loss, millionths": 1e6 * float(missed["learn"][start]),
                "test loss, millionths": 1e6 * float(missed["test"][start]),
                "energy off by, millionths": 1e6 * astray[start].mean(),
            }
        )
body_table = pd.DataFrame(body_rows)
body_table.groupby("network", sort=False).mean().drop(columns="start").reset_index()
```

**Output**

| network | loss, millionths | test loss, millionths | energy off by, millionths |
| --- | --- | --- | --- |
| direct | 39.55 | 38.24 | 4.647e+05 |
| Hamiltonian | 9.672 | 9.402 | 104.4 |
| acceleration | 16.75 | 16.27 | 3.893e+05 |

## Two orbits

<sub>**kind** python</sub>

```python
# @name Two orbits
def draw_bodies():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), layout="constrained")
    which = 0
    for axis, name in zip(axes, ("true", "direct", "Hamiltonian"), strict=False):
        path = body_paths[name] if name == "true" else body_paths[name][0]
        for body in (0, 1):
            axis.plot(path[which, :, body], path[which, :, 2 + body], color=f"C{body}")
        axis.set(
            title=f"{name}, 25 units of time", aspect="equal", xlim=(-2.5, 2.5), ylim=(-2.5, 2.5)
        )
    moments = np.linspace(0, 25, 251)
    for name in ("direct", "Hamiltonian"):
        astray = energy_of_two(body_paths[name]) - energy_of_two(body_paths["true"])
        axes[3].plot(moments, np.median(np.abs(astray), (0, 1)), color=COLORS[name], label=name)
    axes[3].set(title="Energy, off by (middle run)", xlabel="time", yscale="log")
    axes[3].legend()
    return fig


draw_bodies()
```

![cell output](results/2.png)

## From pictures alone

Here nobody tells the network what a place or a momentum is. It sees two pictures in a row of a
swinging rod, has to squeeze them into two numbers, and learns how these move. To read an angle and
an energy from the two numbers, a straight line is fitted on the films it learned from.

## A pendulum seen in pictures

<sub>**kind** python</sub>

```python
# @name A pendulum seen in pictures
SIDE, FRAMES, FILMS = 28, 100, 200


def drawn(angles):
    """A rod hanging from a point above the picture's edge, in gray, for many angles."""
    place = (np.arange(SIDE) + 0.5) / SIDE
    down, across = np.meshgrid(place, place - 0.5, indexing="ij")
    way = np.stack([np.cos(angles), np.sin(angles)], -1)[:, None, None]
    along = np.clip(down * way[..., 0] + across * way[..., 1], 0, 0.85)
    aside = np.hypot(down - along * way[..., 0], across - along * way[..., 1])
    return np.clip((0.08 - aside) * SIDE + 0.5, 0, 1).reshape(len(angles), -1).astype(np.float32)


def filmed(start):
    """Films of a swing of up to 30 degrees, one picture each twentieth of a second. States are the
    angle and a quarter of its speed, in which the energy is 1.875 (1 - cos) + momentum squared."""
    rng = np.random.default_rng(start)
    begin = np.stack([rng.uniform(-np.pi / 6, np.pi / 6, FILMS), rng.uniform(-1, 1, FILMS) / 4], -1)
    swing = lambda s: np.stack([4 * s[..., 1], -15 / 4 * np.sin(s[..., 0])], -1)
    states = follow(swing, begin, 0.05 * (FRAMES + 1), 10 * (FRAMES + 1), FRAMES + 2)
    pictures = drawn(states[..., 0].ravel()).reshape(FILMS, FRAMES + 2, -1)
    pairs = np.concatenate([pictures[:, :-1], pictures[:, 1:]], -1)
    return {"now": pairs[:, :-1], "next": pairs[:, 1:], "state": states[:, 1:-1]}


def energy_in_film(state):
    return 1.875 * (1 - np.cos(state[..., 0])) + state[..., 1] ** 2


films = [filmed(start) for start in range(3)]
pd.DataFrame(
    {"films": [FILMS], "pairs of pictures in each": [FRAMES], "numbers in a pair": [2 * SIDE**2]}
)
```

**Output**

| films | pairs of pictures in each | numbers in a pair |
| --- | --- | --- |
| 200 | 100 | 1568 |

## Learn from the pictures

<sub>**kind** python</sub>

```python
# @name Learn from the pictures
# @timeout 7200
FILM_STEPS, TEST_FILMS = 10_000, 40


def folding(key, ins, outs):
    """Four layers with shortcuts, from a pair of pictures to two numbers or back."""
    sizes = [(ins, WIDTH), (WIDTH, WIDTH), (WIDTH, WIDTH), (WIDTH, outs)]
    keys = jax.random.split(key, 4)
    return [layer(k, a, b) for k, (a, b) in zip(keys, sizes, strict=True)]


def folded(layers, x):
    first, *middle, last = layers
    x = jax.nn.relu(x @ first[0] + first[1])
    for weights, shift in middle:
        x = x + jax.nn.relu(x @ weights + shift)
    return x @ last[0] + last[1]


def film_loss(kind, net, now, later):
    """The pictures have to come back, the two numbers have to move as foretold, and the second has
    to be how much the first changes."""
    small, small_later = folded(net["fold"], now), folded(net["fold"], later)
    back = ((folded(net["unfold"], small) - now) ** 2).mean()
    moved = ((small + slopes_by(kind, net["slopes"], small) - small_later) ** 2).mean()
    change = ((small[:, 1] - (small_later[:, 0] - small[:, 0])) ** 2).mean()
    return back + change + 0.1 * moved


def learn_film(kind, key, now, later):
    keys = jax.random.split(key, 4)
    net = {
        "fold": folding(keys[0], now.shape[-1], 2),
        "unfold": folding(keys[1], 2, now.shape[-1]),
        "slopes": fresh(keys[2], 2, outs_of(kind, 2)),
    }
    still = jax.tree.map(jnp.zeros_like, net)

    def one(state, t):
        net, mean, square = state
        some = jax.random.randint(jax.random.fold_in(keys[3], t), (200,), 0, len(now))
        slope = jax.grad(lambda n: film_loss(kind, n, now[some], later[some]))(net)
        slope = jax.tree.map(lambda g, w: g + 1e-5 * w, slope, net)
        mean = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mean, slope)
        square = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, square, slope)
        now_ = 1e-3 * jnp.sqrt(1 - 0.999 ** (t + 1)) / (1 - 0.9 ** (t + 1))
        net = jax.tree.map(lambda w, m, v: w - now_ * m / (jnp.sqrt(v) + 1e-8), net, mean, square)
        return (net, mean, square), None

    (net, _, _), _ = jax.lax.scan(one, (net, still, still), jnp.arange(FILM_STEPS))
    return net


film_rows, film_paths = [], {}
for start, film in enumerate(films):
    flat = {name: x[TEST_FILMS:].reshape(-1, x.shape[-1]) for name, x in film.items()}
    for kind in ("direct", "Hamiltonian"):
        go = jax.jit(lambda key, a, b: learn_film(kind, key, a, b))
        net = go(jax.random.key(start), flat["now"], flat["next"])
        small = np.asarray(folded(net["fold"], flat["now"]))
        read, *_ = np.linalg.lstsq(np.c_[small, np.ones(len(small))], flat["state"], rcond=None)
        begin = np.asarray(folded(net["fold"], film["now"][:TEST_FILMS, 0]))
        path = run_all(kind, jax.tree.map(lambda x: x[None], net["slopes"]), begin, 99.0, 990, 100)[
            0
        ]
        state = path @ read[:2] + read[2]
        truth = film["state"][:TEST_FILMS]
        film_paths[kind, start] = state
        tests = [film[name][:TEST_FILMS].reshape(-1, 2 * SIDE**2) for name in ("now", "next")]
        film_rows.append(
            {
                "network": kind,
                "start": start,
                "test loss": float(film_loss(kind, net, *tests)),
                "energy off by": ((energy_in_film(state) - energy_in_film(truth)) ** 2).mean(),
                "angle off by, at the end": ((state - truth)[:, -1, 0] ** 2).mean(),
                "angle off by, on average": ((state - truth)[..., 0] ** 2).mean(),
                "read off by": (
                    (np.c_[small, np.ones(len(small))] @ read - flat["state"]) ** 2
                ).mean(),
            }
        )
film_table = pd.DataFrame(film_rows)
film_table.groupby("network", sort=False).mean().drop(columns="start").reset_index()
```

**Output**

| network | test loss | energy off by | angle off by, at the end | angle off by, on average | read off by |
| --- | --- | --- | --- | --- | --- |
| direct | 0.0005776 | 0.01014 | 0.0602 | 0.02079 | 0.0001383 |
| Hamiltonian | 0.0007897 | 0.0003595 | 0.009774 | 0.009533 | 0.0001417 |

## What the films turn into

<sub>**kind** python</sub>

```python
# @name What the films turn into
def draw_films():
    plt.style.use("strata")
    fig = plt.figure(figsize=(14, 5), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 2))
    swing = np.hypot(*films[0]["state"][:TEST_FILMS, 0].T)
    which = int(swing.argmax())
    for axis, moment in zip(top.subplots(1, 12), range(0, 36, 3), strict=True):
        axis.imshow(films[0]["now"][which, moment, : SIDE**2].reshape(SIDE, SIDE), cmap="gray")
        axis.set(xticks=[], yticks=[], title=f"{moment}")
    left, right = bottom.subplots(1, 2)
    truth = films[0]["state"][which]
    for name in ("direct", "Hamiltonian", "true"):
        state = truth if name == "true" else film_paths[name, 0][which]
        left.plot(np.degrees(state[:, 0]), color=COLORS[name], label=name)
        right.plot(energy_in_film(state), color=COLORS[name])
    left.set(
        title="Angle, foretold from the first pair of pictures", xlabel="picture", ylim=(-60, 45)
    )
    right.set(title="Energy", xlabel="picture", ylim=0)
    left.legend(loc="lower center", ncols=3)
    return fig


draw_films()
```

![cell output](results/3.png)

## What makes the difference?

Three questions that the paper leaves open, or answers in words only. Does the direct network drift
because of the noise? What becomes of a system that does lose energy? And is running backwards
something that only this network can do?

## There and back again

<sub>**kind** python</sub>

```python
# @name There and back again
def there_and_back(kind, net, state):
    """How far from its start a path ends that runs 20 units of time there and as many back, and how
    much a small patch of starts has grown on the way there."""
    ahead = lambda s: run(kind, net, s[None], SPAN, 4000, 2)[0, -1]
    end = ahead(state)
    back = run(kind, net, end[None], -SPAN, 4000, 2)[0, -1]
    return jnp.linalg.norm(back - state), jnp.abs(jnp.linalg.det(jax.jacfwd(ahead)(state)))


back_rows = []
for system in ENERGY:
    begin = some_starts(np.random.default_rng(100), system, RUNS)
    for kind in KINDS:
        with jax.enable_x64(True):
            exact = jax.tree.map(
                lambda x: jnp.asarray(np.asarray(x), jnp.float64), nets[system, kind]
            )
            each = jax.vmap(
                jax.vmap(lambda n, s, kind=kind: there_and_back(kind, n, s), (None, 0)), (0, None)
            )
            missed, grown = (
                np.asarray(x) for x in jax.jit(each)(exact, jnp.asarray(begin, jnp.float64))
            )
        back_rows.append(
            {
                "system": system,
                "network": kind,
                "back at the start, at worst off by": missed.max(),
                "a patch grows, at least": grown.min(),
                "a patch grows, at most": grown.max(),
            }
        )
back_table = pd.DataFrame(back_rows)
back_table
```

**Output**

| system | network | back at the start, at worst off by | a patch grows, at least | a patch grows, at most |
| --- | --- | --- | --- | --- |
| spring | direct | 1.11e-10 | 0.4465 | 2.643 |
| spring | Hamiltonian | 2.37e-10 | 1 | 1 |
| spring | acceleration | 4.812e-11 | 0.5414 | 4.506 |
| pendulum | direct | 6.476e-09 | 0.4965 | 3.588 |
| pendulum | Hamiltonian | 6.489e-09 | 1 | 1 |
| pendulum | acceleration | 7.595e-09 | 0.7042 | 1.538 |

## The same without noise, and with friction

<sub>**kind** python</sub>

```python
# @name The same without noise, and with friction
# @timeout 1800
def rubbed(state):
    """The pendulum again, with friction that takes a fifth of the momentum in each unit of time."""
    slopes = TRUE_SLOPES["pendulum"](state)
    return slopes - 0.2 * np.stack([np.zeros_like(state[..., 1]), state[..., 1]], -1)


def rubbed_runs(rng):
    states = follow(rubbed, some_starts(rng, "pendulum", 25), 3.0, 880, 45)
    return (states + 0.1 * rng.standard_normal(states.shape)).reshape(-1, 2), rubbed(
        states
    ).reshape(-1, 2)


SETTINGS = {
    ("spring", "no noise"): lambda rng: watched(rng, "spring", 0.0)[:2],
    ("pendulum", "no noise"): lambda rng: watched(rng, "pendulum", 0.0)[:2],
    ("pendulum", "friction"): rubbed_runs,
}
other_rows = []
for (system, setting), draw in SETTINGS.items():
    x, slopes = (
        np.stack(part) for part in zip(*(draw(np.random.default_rng(s)) for s in range(STARTS)))
    )
    begin = some_starts(np.random.default_rng(100), system, RUNS)
    rule = rubbed if setting == "friction" else TRUE_SLOPES[system]
    truth = follow(rule, begin, SPAN, 4000, 201)
    longer = STRETCH if setting == "friction" else 1.0
    for kind in ("direct", "Hamiltonian"):
        net, _ = learn_all(kind, x, slopes, STEPS, None, 1e-4)
        path = run_all(kind, net, begin, SPAN * longer, 4000, 201)
        energy = ENERGY[system]
        astray = (energy(path[..., 0], path[..., 1]) - energy(truth[..., 0], truth[..., 1])) ** 2
        other_rows.append(
            {
                "system": system,
                "setting": setting,
                "network": kind,
                "energy off by": astray.mean(),
                "place off by, at the end": ((path - truth)[:, :, -1] ** 2).mean(),
            }
        )
other_table = pd.DataFrame(other_rows)
other_table
```

**Output**

| system | setting | network | energy off by | place off by, at the end |
| --- | --- | --- | --- | --- |
| spring | no noise | direct | 1.89e-06 | 0.006593 |
| spring | no noise | Hamiltonian | 5.327e-06 | 0.01643 |
| pendulum | no noise | direct | 0.002195 | 0.3644 |
| pendulum | no noise | Hamiltonian | 3.034e-05 | 0.3274 |
| pendulum | friction | direct | 0.01135 | 0.01145 |
| pendulum | friction | Hamiltonian | 8.995 | 1.607 |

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


SYSTEMS = tuple(ENERGY)
fitted = loss_table.groupby(["system", "network"]).mean()
followed = run_table.groupby(["system", "network"]).mean()
two = body_table.groupby("network").mean()
seen = film_table.groupby("network").mean()


def times(table, column, system=None):
    """The Hamiltonian network's error as a share of the direct one's."""
    ours, theirs = (
        table.loc[(system, name) if system else name, column] for name in ("Hamiltonian", "direct")
    )
    return ours / theirs


def kept_against_energy(net, states, energy):
    """Over some states, what the network learned to keep against the energy: how well they go
    together, and how much the one rises with the other."""
    learned = np.asarray(through(net, single(states)))[:, 0]
    return np.corrcoef(learned, energy)[0, 1], np.polyfit(energy, learned, 1)[0]


matches = {
    system: [
        kept_against_energy(
            jax.tree.map(lambda x, s=start: x[s], net), states[start], energy(states[start])
        )
        for start in range(len(states))
    ]
    for system, net, states, energy in (
        *(
            (
                name,
                nets[name, "Hamiltonian"],
                data[name][2],
                lambda s, e=ENERGY[name]: e(s[:, 0], s[:, 1]),
            )
            for name in SYSTEMS
        ),
        ("two bodies", body_nets["Hamiltonian"], parts["test"], energy_of_two),
    )
}
losses_near = [times(fitted, c, s) for s in SYSTEMS for c in ("test loss", "halfway")]
energy_shares = [times(followed, "energy off by", system) for system in SYSTEMS]
place_shares = [times(followed, "place off by, at the end", system) for system in SYSTEMS]
back_off = back_table.groupby("network")["back at the start, at worst off by"].max()
claims = pd.DataFrame(
    [
        (
            "It learns as well as a network that gives the slopes directly, and as fast",
            "; ".join(
                f"{s}: test loss {fitted.loc[(s, 'Hamiltonian'), 'test loss']:.4f} and "
                f"{fitted.loc[(s, 'direct'), 'test loss']:.4f}"
                for s in SYSTEMS
            )
            + "; halfway too they are level",
            word(abs(share - 1) <= 0.1 for share in losses_near),
        ),
        (
            "Over a long run it keeps the energy far better",
            "; ".join(
                f"{s}: off by {followed.loc[(s, 'Hamiltonian'), 'energy off by']:.5f} and "
                f"{followed.loc[(s, 'direct'), 'energy off by']:.3f}"
                for s in SYSTEMS
            ),
            word([energy_shares[0] <= 0.1, energy_shares[1] <= 0.75]),
        ),
        (
            "The direct network drifts away from the truth, the Hamiltonian one slowly or not at all",
            "; ".join(
                f"{words}: "
                + ", ".join(
                    f"{s} {followed.loc[(s, 'Hamiltonian'), column]:.2f} and "
                    f"{followed.loc[(s, 'direct'), column]:.2f}"
                    for s in SYSTEMS
                )
                for words, column in (
                    ("place and momentum off at time 20", "place off by, at the end"),
                    ("each at its best pace", "the same at its best pace"),
                )
            ),
            word(share <= 0.5 for share in place_shares),
        ),
        (
            "What it learns to keep is the energy, up to a constant",
            "; ".join(
                f"{s}: together {min(r for r, _ in pairs):.4f}, rises by "
                f"{min(k for _, k in pairs):.2f} to {max(k for _, k in pairs):.2f}"
                for s, pairs in matches.items()
            ),
            word(r > 0.99 and abs(k - 1) <= 0.1 for pairs in matches.values() for r, k in pairs),
        ),
        (
            "With two bodies its losses are ten times lower, its energy error thousands of times",
            f"test loss {1 / times(two, 'test loss, millionths'):.1f} times lower, energy error "
            f"{1 / times(two, 'energy off by, millionths'):,.0f} times",
            word(
                [
                    times(two, "test loss, millionths") <= 0.2,
                    times(two, "energy off by, millionths") <= 0.01,
                ]
            ),
        ),
        (
            "On a real pendulum it fits less well and keeps the energy better",
            "its data could not be had",
            "not tested",
        ),
        (
            "It learns from pictures, and keeps the energy there too",
            f"energy off by {seen.loc['Hamiltonian', 'energy off by']:.5f} and "
            f"{seen.loc['direct', 'energy off by']:.5f}; angle after 100 pictures "
            f"{seen.loc['Hamiltonian', 'angle off by, at the end']:.4f} and "
            f"{seen.loc['direct', 'angle off by, at the end']:.4f}",
            word(
                [
                    times(seen, "energy off by") <= 0.1,
                    times(seen, "angle off by, at the end") <= 0.5,
                ]
            ),
        ),
        (
            "It can be run backwards perfectly",
            f"20 units of time there and back: off by {back_off['Hamiltonian']:.0e} at worst",
            word([back_off["Hamiltonian"] <= 1e-3]),
        ),
    ],
    columns=["the paper says", "here", "verdict"],
)
claims
```

**Output**

| the paper says | here | verdict |
| --- | --- | --- |
| It learns as well as a network that gives the slopes directly, and as fast | spring: test loss 0.0375 and 0.0379; pendulum: test loss 0.0344 and 0.0342; halfway too they are level | holds |
| Over a long run it keeps the energy far better | spring: off by 0.00014 and 0.039; pendulum: off by 0.00123 and 0.092 | holds |
| The direct network drifts away from the truth, the Hamiltonian one slowly or not at all | place and momentum off at time 20: spring 0.39 and 0.39, pendulum 5.58 and 4.53; each at its best pace: spring 0.15 and 0.07, pendulum 0.65 and 1.53 | does not hold |
| What it learns to keep is the energy, up to a constant | spring: together 0.9983, rises by 0.95 to 0.98; pendulum: together 0.9992, rises by 0.99 to 1.01; two bodies: together 0.9896, rises by 0.97 to 0.99 | in part |
| With two bodies its losses are ten times lower, its energy error thousands of times | test loss 4.1 times lower, energy error 4,450 times | in part |
| On a real pendulum it fits less well and keeps the energy better | its data could not be had | not tested |
| It learns from pictures, and keeps the energy there too | energy off by 0.00036 and 0.01014; angle after 100 pictures 0.0098 and 0.0602 | holds |
| It can be run backwards perfectly | 20 units of time there and back: off by 6e-09 at worst | holds |

## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **Averages.** Each network learns from five starts, or from three for two bodies and for pictures,
  each on data of its own. The paper shows one start.
- **The pictures are drawn by the notebook**, and not by OpenAI's Gym: a light rod on black, of 28
  by 28 points, that swings as Gym's pendulum does.
- **The real pendulum is missing.** Its data come from the web pages of *Science*, which this
  notebook could not reach.
- **Fixed steps.** The runs are worked out with small even steps in double precision, not with steps
  that adapt.

A cell that says *not tested* is one where there was nothing simple to add.

## The main claims, tested

<sub>**kind** python</sub>

```python
# @name The main claims, tested
NOTHING = ("", "not tested")
told = {s: followed.loc[(s, "acceleration"), "energy off by"] for s in SYSTEMS}
told["two bodies"] = two.loc["acceleration", "energy off by, millionths"]
ours = {s: followed.loc[(s, "Hamiltonian"), "energy off by"] for s in SYSTEMS}
ours["two bodies"] = two.loc["Hamiltonian", "energy off by, millionths"]
other = other_table.set_index(["setting", "system", "network"])
quiet = {
    s: [other.loc[("no noise", s, name), "place off by, at the end"] for name in KINDS[:2]]
    for s in SYSTEMS
}
rubbing = [other.loc[("friction", "pendulum", name), "energy off by"] for name in KINDS[:2]]
WHERE = (
    "section 3.2; table 1",
    "abstract; section 3.2; table 1",
    "section 3.2; figure 2",
    "section 3.2; figure 2",
    "section 4.2; table 1",
    "section 3.2; table 1",
    "abstract; section 5; table 1; figure 4",
    "abstract; section 6",
)
BEYOND = {
    1: (
        "next to a network told only that places move with the momentum: its energy error is "
        + ", ".join(f"{told[s] / ours[s]:,.0f} times as large ({s})" for s in told),
        word(ours[s] <= told[s] / 2 for s in told),
    ),
    2: (
        "with no noise on what it learns from: "
        + "; ".join(f"{s} {mine:.1g} and {theirs:.1g}" for s, (theirs, mine) in quiet.items()),
        word(mine <= theirs / 2 for theirs, mine in quiet.values()),
    ),
    3: (
        "with friction, is its energy still no worse than the direct network's? off by "
        f"{rubbing[1]:.2f} and {rubbing[0]:.3f}",
        word([rubbing[1] <= rubbing[0]]),
    ),
    7: (
        "does that take a Hamiltonian? the direct network comes back as well, off by "
        f"{back_off['direct']:.0e}; only the size of a patch of starts is special",
        word([back_off["direct"] > 1e-3]),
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
| It learns as well as a network that gives the slopes directly, and as fast | section 3.2; table 1 | spring: test loss 0.0375 and 0.0379; pendulum: test loss 0.0344 and 0.0342; halfway too they are level | holds |  | not tested |
| Over a long run it keeps the energy far better | abstract; section 3.2; table 1 | spring: off by 0.00014 and 0.039; pendulum: off by 0.00123 and 0.092 | holds | next to a network told only that places move with the momentum: its energy error is 74 times as large (spring), 26 times as large (pendulum), 3,728 times as large (two bodies) | holds |
| The direct network drifts away from the truth, the Hamiltonian one slowly or not at all | section 3.2; figure 2 | place and momentum off at time 20: spring 0.39 and 0.39, pendulum 5.58 and 4.53; each at its best pace: spring 0.15 and 0.07, pendulum 0.65 and 1.53 | does not hold | with no noise on what it learns from: spring 0.02 and 0.007; pendulum 0.3 and 0.4 | does not hold |
| What it learns to keep is the energy, up to a constant | section 3.2; figure 2 | spring: together 0.9983, rises by 0.95 to 0.98; pendulum: together 0.9992, rises by 0.99 to 1.01; two bodies: together 0.9896, rises by 0.97 to 0.99 | in part | with friction, is its energy still no worse than the direct network's? off by 9.00 and 0.011 | does not hold |
| With two bodies its losses are ten times lower, its energy error thousands of times | section 4.2; table 1 | test loss 4.1 times lower, energy error 4,450 times | in part |  | not tested |
| On a real pendulum it fits less well and keeps the energy better | section 3.2; table 1 | its data could not be had | not tested |  | not tested |
| It learns from pictures, and keeps the energy there too | abstract; section 5; table 1; figure 4 | energy off by 0.00036 and 0.01014; angle after 100 pictures 0.0098 and 0.0602 | holds |  | not tested |
| It can be run backwards perfectly | abstract; section 6 | 20 units of time there and back: off by 6e-09 at worst | holds | does that take a Hamiltonian? the direct network comes back as well, off by 6e-09; only the size of a patch of starts is special | does not hold |

## Use it

- **Use it when the energy is really kept**, and a run has to stay sane for a long time. For two
  bodies nothing else here came close.
- **Do not use it where there is friction.** It cannot lose energy, and ends far worse than a plain
  network. Later networks add a part for what is lost, for one
  [dissipative Hamiltonian networks](https://arxiv.org/abs/2201.10085).
- **The right energy is not the right moment.** Here it kept a pendulum swinging as high as it
  should, and still was out of step after twenty units of time, like the others.
- **Try telling less first.** Others found that most of the gain can come from telling the network
  that places move with the momentum ([Gruver and others, 2022](https://arxiv.org/abs/2202.04836)).
  On these systems that helped, but less.
- **Ready-made.** The authors' [code](https://github.com/greydanus/hamiltonian-nn), in PyTorch.
- **Cite the paper** for the idea: Greydanus, Dzamba and Yosinski, *Hamiltonian Neural Networks*,
  NeurIPS 2019. Cite this notebook for the check.

*Data: all drawn by the notebook.*
