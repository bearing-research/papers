# @name Bloom filters, plain and learned
import time

import numba


@njit
def spread(text, start, end):
    """Two whole numbers out of an address, as if at random."""
    h = np.uint64(0xCBF29CE484222325)
    for i in range(start, end):
        h = (h ^ np.uint64(text[i])) * np.uint64(0x100000001B3)
    a = mixed(h)
    return a, mixed(a ^ np.uint64(0x9E3779B97F4A7C15)) | np.uint64(1)


@njit
def fill(bits, tests, text, edges):
    for i in range(len(edges) - 1):
        a, b = spread(text, edges[i], edges[i + 1])
        for k in range(tests):
            bits[(a + np.uint64(k) * b) % np.uint64(len(bits))] = True


@njit
def ask(bits, tests, text, edges):
    found = np.ones(len(edges) - 1, np.bool_)
    for i in range(len(found)):
        a, b = spread(text, edges[i], edges[i + 1])
        for k in range(tests):
            if not bits[(a + np.uint64(k) * b) % np.uint64(len(bits))]:
                found[i] = False
                break
    return found


def bloom(addresses, rate):
    """The smallest filter that says yes to all of these, and wrongly to this share of others."""
    sizes = {k: int(-k * len(addresses) / np.log(1 - rate ** (1 / k))) + 1 for k in range(1, 40)}
    tests = min(sizes, key=sizes.get)
    # One byte a bit while it runs, for speed. Its size is counted in bits.
    bits = np.zeros(sizes[tests], bool)
    fill(bits, tests, *as_text(addresses))
    return bits, tests


def microseconds(work, text, edges, times=3):
    """How long an address takes on one core."""
    taken = []
    numba.set_num_threads(1)
    for _ in range(times):
        start = time.perf_counter()
        work(text, edges)
        taken.append((time.perf_counter() - start) / (len(edges) - 1) * 1e6)
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    return min(taken)


score = {
    name: scores(network_parts, *as_text(some))
    for name, some in (("phishing", phishing), ("set", to_set), ("test", to_test), ("links", links))
}
others = {"test": to_test, "links": links}
network_takes = microseconds(lambda *some: scores(network_parts, *some), *as_text(to_test))
rows = []
for rate in (0.05, 0.01, 0.001):
    plain_bits, plain_tests = bloom(phishing, rate)
    # Half of the false positives may come from the network, half from the filter behind it.
    bar = np.quantile(score["set"], 1 - rate / 2)
    missed = phishing[score["phishing"] <= bar]
    bits, tests = bloom(missed, rate / 2)
    if not (ask(bits, tests, *as_text(missed)).all()):
        raise ValueError("a phishing address was let through")
    wrong = {
        name: ((score[name] > bar) | ask(bits, tests, *as_text(some))).mean()
        for name, some in others.items()
    }
    plain_wrong = {
        name: ask(plain_bits, plain_tests, *as_text(some)).mean() for name, some in others.items()
    }
    rows.append(
        {
            "target, %": 100 * rate,
            "plain filter, MB": len(plain_bits) / 8e6,
            "learned, MB": (MODEL_BITS + len(bits)) / 8e6,
            "smaller by, %": 100 * (1 - (MODEL_BITS + len(bits)) / len(plain_bits)),
            "phishing it misses, %": 100 * len(missed) / len(phishing),
            "plain, wrong on the test, %": 100 * plain_wrong["test"],
            "learned, wrong on the test, %": 100 * wrong["test"],
            "plain, wrong on Hacker News, %": 100 * plain_wrong["links"],
            "learned, wrong on Hacker News, %": 100 * wrong["links"],
            "plain, µs an address": microseconds(
                lambda *some, bits=plain_bits, tests=plain_tests: ask(bits, tests, *some),
                *as_text(to_test),
            ),
            "network, µs an address": network_takes,
        }
    )
filters = pd.DataFrame(rows).round({"target, %": 6}).set_index("target, %")
filters.round(3).reset_index()
