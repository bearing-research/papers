# @name Train them all
# @timeout 7200
import os
from concurrent.futures import ThreadPoolExecutor

from threadpoolctl import threadpool_limits

SMALL, LARGE = "MLP 1x512", "MLP 3x512"
HIDDEN = {SMALL: (512,), LARGE: (512, 512, 512)}
# The paper's own small network stops at 99.3% on random labels.
UNTIL = {SMALL: 99.0, LARGE: 99.9}
DECAY = 5e-4
# Network, pictures, the share of labels made random, and weight decay.
RUNS = [
    *((net, "photos", wrong, decay) for net in HIDDEN for wrong in (0, 1) for decay in (0, DECAY)),
    *((SMALL, "photos", wrong, 0) for wrong in (0.2, 0.4, 0.6, 0.8)),
    *((SMALL, pictures, 0, 0) for pictures in ("shuffled", "random pixels", "gaussian")),
]


def with_wrong(labels, share, rng):
    """These labels, with this share of them drawn again, evenly from the ten."""
    return np.where(rng.random(len(labels)) < share, rng.integers(10, size=len(labels)), labels)


def changed(kind, x, rng):
    if kind == "shuffled":  # the same new order for every picture
        return x[:, np.random.default_rng(1).permutation(x.shape[1])]
    if kind == "random pixels":  # another order for each
        return rng.permuted(x, axis=1)
    if kind == "gaussian":  # nothing of the picture is left
        return rng.standard_normal(x.shape, dtype="f4")
    return x


def one_network(run):
    net, kind, wrong, decay = run
    rng = np.random.default_rng(2)
    train, test = ((changed(kind, x, rng), y) for x, y in (seen, unseen))
    train = train[0], with_wrong(train[1], wrong, rng)
    history = learn(train, test, HIDDEN[net], decay=decay, until=UNTIL[net])
    return history.assign(network=net, pictures=kind, wrong=wrong, decay=decay)


seen, unseen = ((whitened(x), y) for x, y in (photos["train"], photos["test"]))
with threadpool_limits(1), ThreadPoolExecutor(os.cpu_count()) as pool:
    networks = pd.concat(pool.map(one_network, RUNS), ignore_index=True)
ends = networks.groupby(["network", "pictures", "wrong", "decay"], sort=False).last()
ends.round({"loss": 2, "train": 2, "test": 2}).reset_index()
