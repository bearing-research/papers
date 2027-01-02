# @name Two small networks, taught on true labels and on nonsense
# @fetch digits_train https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz
# @fetch digits_train_labels https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz
# @fetch digits_test https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz
# @fetch digits_test_labels https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz
# @fetch clothes_train https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-images-idx3-ubyte.gz
# @fetch clothes_train_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-labels-idx1-ubyte.gz
# @fetch clothes_test https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-images-idx3-ubyte.gz
# @fetch clothes_test_labels https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-labels-idx1-ubyte.gz
# @timeout 7200
# The paper's two: for digits a plain one with layers of 2,500, 1,500 and 500, for clothes one with
# two convolutions (5 by 5, 32 and 64 filters) and a layer of 1,024. Each learns from the first
# 5,000 pictures, once with their labels and once with the same labels dealt out by chance, until
# it knows more than 97 of 100 of them by heart.
import gzip

TAUGHT_ON, BATCH = 5_000, 100


def read_idx(path):
    raw = gzip.decompress(open(path, "rb").read())
    sizes = [int.from_bytes(raw[4 + 4 * n : 8 + 4 * n], "big") for n in range(raw[3])]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * raw[3]).reshape(sizes)


files = {
    "digits": (digits_train, digits_train_labels, digits_test, digits_test_labels),
    "clothes": (clothes_train, clothes_train_labels, clothes_test, clothes_test_labels),
}
small_data = {}
for name, paths in files.items():
    x, y, x_test, y_test = map(read_idx, paths)
    small_data[name] = {
        "x": (x[:TAUGHT_ON, :, :, None] / 255).astype(np.float32),
        "y": y[:TAUGHT_ON].astype(np.int32),
        "x test": (x_test[..., None] / 255).astype(np.float32),
        "y test": y_test.astype(np.int32),
    }
SHAPES = {
    "digits": ((784, 2500), (2500, 1500), (1500, 500), (500, 10)),
    "clothes": ((25, 32), (25 * 32, 64), (7 * 7 * 64, 1024), (1024, 10)),
}


def fresh(name, seed):
    keys = jax.random.split(jax.random.key(seed), 4)
    return [
        (jax.random.normal(k, s) * (2 / s[0]) ** 0.5, jnp.zeros(s[1]))
        for k, s in zip(keys, SHAPES[name], strict=True)
    ]


def small_body(net, x, guided=False):
    """Up to the last convolution's maps, or for the plain network the picture itself. A
    convolution is written as one multiplication of each place's 5 by 5 neighbors."""
    if net[0][0].shape[0] == 784:
        return x
    for w, b in net[:2]:
        side = x.shape[1]
        x = jnp.pad(x, ((0, 0), (2, 2), (2, 2), (0, 0)))
        near = [x[:, i : i + side, j : j + side] for i in range(5) for j in range(5)]
        x = bend(jnp.concatenate(near, -1) @ w + b, guided)
        x = x.reshape(len(x), side // 2, 2, side // 2, 2, -1).max((2, 4))
    return x


def small_top(net, x, guided=False):
    layers = net if net[0][0].shape[0] == 784 else net[2:]
    x = x.reshape(len(x), -1)
    for w, b in layers[:-1]:
        x = bend(x @ w + b, guided)
    w, b = layers[-1]
    return x @ w + b


def small_scores(net, x):
    return small_top(net, small_body(net, x))


@jax.jit
def one_pass(net, memory, x, y, key):
    """All pictures once, in batches, by Adam with steps of 0.001. Also gives the share it got
    right on the way."""

    def loss(net, x, y):
        scores = small_scores(net, x)
        lost = -jnp.take_along_axis(jax.nn.log_softmax(scores), y[:, None], 1).mean()
        return lost, (scores.argmax(1) == y).mean()

    def step(held, rows):
        net, first, second, turn = held
        slopes, right_now = jax.grad(loss, has_aux=True)(net, x[rows], y[rows])
        turn = turn + 1
        first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, slopes)
        second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, second, slopes)
        net = jax.tree.map(
            lambda w, m, v: (
                w - 1e-3 * (m / (1 - 0.9**turn)) / (jnp.sqrt(v / (1 - 0.999**turn)) + 1e-8)
            ),
            net,
            first,
            second,
        )
        return (net, first, second, turn), right_now

    order = jax.random.permutation(key, len(x)).reshape(-1, BATCH)
    (net, *memory), rights = jax.lax.scan(step, (net, *memory), order)
    return net, tuple(memory), rights.mean()


def right(net, x, y):
    parts = [small_scores(net, x[n : n + 1000]).argmax(1) for n in range(0, len(x), 1000)]
    return float((jnp.concatenate(parts) == y).mean())


def taught_small(name, labels, seed, most=100):
    net = fresh(name, seed)
    none = jax.tree.map(jnp.zeros_like, net)
    memory, x = (none, none, 0.0), jnp.asarray(small_data[name]["x"])
    for turn in range(most):
        order = jax.random.key(1000 * seed + turn)
        net, memory, knows = one_pass(net, memory, x, labels, order)
        if knows > 0.97:
            break
    return net, turn + 1


rows, small_nets = [], {}
for name, parts in small_data.items():
    # Each from a start of its own, so that no likeness is left over from a shared one.
    for seed, labels in enumerate(("true", "dealt out by chance")):
        told = parts["y"] if labels == "true" else np.random.default_rng(0).permutation(parts["y"])
        net, passes = taught_small(name, jnp.asarray(told), seed)
        small_nets[name, labels] = net
        rows.append(
            {
                "pictures": name,
                "labels": labels,
                "passes": passes,
                "right on those taught": right(net, parts["x"], told),
                "right on new ones": right(net, parts["x test"], parts["y test"]),
            }
        )
taught_runs = pd.DataFrame(rows)
taught_runs
