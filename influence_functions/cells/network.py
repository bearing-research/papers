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
