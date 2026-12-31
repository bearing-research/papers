# @name One round of training, from a thousand links to ten million
import time


def one_round(matrix, first, second):
    """Forward, loss and backward on a graph whose nodes hold no words. Every node counts as
    the first kind, as in the paper: the answer does not matter, only the time."""
    hidden = np.maximum(matrix @ first, 0)
    error = softmax(matrix @ (hidden @ second))
    loss = -np.log(error[:, 0] + 1e-30).mean()
    error[:, 0] -= 1
    sent = matrix.T @ (error / len(error))
    return loss, matrix.T @ (sent @ second.T * (hidden > 0)), hidden.T @ sent


def time_a_round(count, seed=0, rounds=7):
    """The middle time of a round on a random graph with this many links."""
    random, nodes = np.random.default_rng(seed), count // 2
    ends = random.integers(0, nodes, (2, count))
    links = sp.coo_matrix((np.ones(count, np.float32), ends), (nodes, nodes)).tocsr()
    matrix = normalized(links + links.T + sp.identity(nodes, dtype=np.float32, format="csr"))
    first = 0.1 * random.standard_normal((nodes, HIDDEN), np.float32)
    second = 0.1 * random.standard_normal((HIDDEN, 2), np.float32)
    took = []
    for _ in range(rounds):
        start = time.perf_counter()
        one_round(matrix, first, second)
        took.append(time.perf_counter() - start)
    return np.median(took)


scaling = pd.DataFrame({"links": [10**n for n in range(3, 8)]})
scaling["seconds a round"] = [time_a_round(count) for count in scaling["links"]]
scaling["millionths of a second a link"] = 1e6 * scaling["seconds a round"] / scaling["links"]


def power(some):
    """Time grows as links to this power."""
    return np.polyfit(np.log(some["links"]), np.log(some["seconds a round"]), 1)[0]


growth = {
    "from 1,000 links": power(scaling),
    "from 100,000 links": power(scaling[scaling["links"] >= 100_000]),
}
scaling.round(4)
