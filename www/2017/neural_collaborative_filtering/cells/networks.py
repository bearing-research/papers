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
