# @name Make the tasks
import os
from concurrent.futures import ThreadPoolExecutor

from threadpoolctl import threadpool_limits


def shuffled(pictures, count, side=28, seed=0):
    """Tasks that are the same pictures, each with a middle square of pixels in its own order."""
    edge = (28 - side) // 2
    square = np.arange(784).reshape(28, 28)[edge : 28 - edge, edge : 28 - edge].ravel()
    tasks = []
    for number in range(count):
        order = np.arange(784)
        order[square] = np.random.default_rng([seed, number]).permutation(square)
        tasks.append({"order": order, **pictures})
    return tasks


def two_at_a_time(pictures):
    """Five tasks: 0 or 1, 2 or 3, and so on. The network always picks among all ten."""
    pairs = []
    for low in range(0, 10, 2):
        parts = {}
        for part, (images, labels) in pictures.items():
            wanted = labels // 2 == low // 2
            parts[part] = images[wanted], labels[wanted]
        pairs.append({"order": np.arange(784), **parts})
    return pairs


def side_by_side(work, jobs):
    """Do the jobs at once, one core each."""
    with threadpool_limits(1), ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(work, jobs))
