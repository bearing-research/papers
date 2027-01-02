# @name Learn words from the words around them
import heapq
from typing import NamedTuple

from numba import get_num_threads, njit, prange

FALSE_WORDS = 1 << 22  # false words are drawn from a list this long


class Way(NamedTuple):
    """How to learn. The paper's settings, but for a text fifty times shorter: smaller vectors,
    four times through the text, and fewer frequent words left out."""

    how: str = "false words"  # or "noise contrast", or "tree"
    many: int = 5  # false words for each true one
    leave_out: float = 1e-4  # words more frequent than this are left out at random. 0: none are
    power: float = 0.75  # false words are drawn by frequency to this power
    size: int = 100
    window: int = 5
    rate: float = 0.025
    rounds: int = 4


def tree(counts):
    """Huffman's tree: frequent words get short paths. For each word, the inner nodes on the way
    from the root, and whether to turn right there."""
    size = len(counts)
    heap = [(int(c), n) for n, c in enumerate(counts)]
    heapq.heapify(heap)
    parent, right = np.zeros(2 * size - 1, np.int64), np.zeros(2 * size - 1, np.int8)
    for node in range(size, 2 * size - 1):
        (a, one), (b, other) = heapq.heappop(heap), heapq.heappop(heap)
        parent[one] = parent[other] = node
        right[other] = 1
        heapq.heappush(heap, (a + b, node))
    nodes, turns, ends = [], [], [0]
    for word in range(size):
        path, node = [], word
        while node != 2 * size - 2:
            path.append((parent[node] - size, right[node]))
            node = parent[node]
        for at, turn in reversed(path):
            nodes.append(at)
            turns.append(turn)
        ends.append(len(nodes))
    return np.array(ends), np.array(nodes, np.int32), np.array(turns, np.int8)


@njit(fastmath=True, inline="always")
def one_pair(inside, outside, bias, change, word, target, label, less, rate):
    """Move `target` toward `word` if they were seen together, and away if not."""
    # No views of rows here: all threads would count them in one place, and wait for each other.
    score = bias[target] - less
    for d in range(inside.shape[1]):
        score += inside[word, d] * outside[target, d]
    # In single precision throughout, or the next loop takes much longer.
    step = np.float32(rate * (label - 1 / (1 + np.exp(-score))))
    for d in range(inside.shape[1]):
        change[d] += step * outside[target, d]
        outside[target, d] += step * inside[word, d]
    return step


@njit(parallel=True, fastmath=True)
def run(text, keep, false, noise, ends, nodes, turns, inside, outside, bias, setup):
    """Several threads go through the text at once and change the same vectors without waiting for
    each other, as the authors' program does. So no two runs are quite the same."""
    how, many, window, rate, rounds, seed = setup
    threads = get_num_threads()
    size = inside.shape[1]
    part = len(text) // threads
    for thread in prange(threads):
        dice = np.uint64(seed * 1000 + thread + 1)
        change, held = np.zeros(size, np.float32), np.empty(1000, np.int64)
        for a_round in range(rounds):
            at, stop = thread * part, (thread + 1) * part
            while at < stop:
                done = (a_round + (at - thread * part) / part) / rounds
                now = np.float32(rate * max(1 - done, 1e-4))
                length = 0
                while at < stop and length < 1000:
                    word = text[at]
                    at += 1
                    if word < 0:
                        break
                    dice = dice * np.uint64(25214903917) + np.uint64(11)
                    if keep[word] * 65536 > (dice >> np.uint64(16)) & np.uint64(0xFFFF):
                        held[length] = word
                        length += 1
                for here in range(length):
                    dice = dice * np.uint64(25214903917) + np.uint64(11)
                    near = window - int((dice >> np.uint64(16)) % np.uint64(window))
                    true = held[here]
                    for there in range(max(0, here - near), min(length, here + near + 1)):
                        if there == here:
                            continue
                        word = held[there]
                        change[:] = 0
                        if how == 2:
                            for n in range(ends[true], ends[true + 1]):
                                one_pair(
                                    inside, outside, bias, change, word, nodes[n],
                                    np.float32(1 - turns[n]), np.float32(0), now,
                                )  # fmt: skip
                        else:
                            for n in range(many + 1):
                                target, label = true, np.float32(1)
                                if n:
                                    dice = dice * np.uint64(25214903917) + np.uint64(11)
                                    drawn = (dice >> np.uint64(16)) % np.uint64(len(false))
                                    target, label = false[drawn], np.float32(0)
                                    if target == true:
                                        continue
                                less = noise[target] if how == 1 else np.float32(0)
                                step = one_pair(
                                    inside, outside, bias, change, word, target, label, less, now
                                )
                                if how == 1:
                                    bias[target] += step
                        for d in range(size):
                            inside[word, d] += change[d]


HOWS = ("false words", "noise contrast", "tree")


def learn(way, text, seed=0):
    """A vector for each word."""
    share = text.counts / text.counts.sum()
    keep = np.ones(len(share), np.float32)
    if way.leave_out:
        keep = np.minimum(1, np.sqrt(way.leave_out / share)).astype(np.float32)
    odds = text.counts**way.power / (text.counts**way.power).sum()
    false = np.repeat(np.arange(len(odds)), np.ceil(odds * FALSE_WORDS).astype(int))
    rng = np.random.default_rng(seed)
    inside = ((rng.random((len(odds), way.size)) - 0.5) / way.size).astype(np.float32)
    outside, bias = np.zeros_like(inside), np.zeros(len(odds), np.float32)
    noise = np.log(way.many * odds).astype(np.float32)
    if way.how == "noise contrast":
        bias[:] = np.log(share)
    branches = tree(text.counts if way.how == "tree" else text.counts[:2])
    setup = (HOWS.index(way.how), way.many, way.window, way.rate, way.rounds, seed)
    false = false.astype(np.int32)
    run(text.row, keep, false, noise, *branches, inside, outside, bias, setup)
    return inside
