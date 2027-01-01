# @name Every setting, on digits
# @timeout 3600
from concurrent.futures import ThreadPoolExecutor

DIGIT_STEPS = 5000
# What learns: the layers, whether the steps shrink, and the sizes of step that are tried.
LEARNERS = {
    "logistic regression": (((784, 10),), True, (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)),
    "a network": (((784, 100), (100, 10)), False, (0.0003, 0.001, 0.003, 0.01, 0.03)),
}


def side_by_side(job, jobs):
    """Four at a time, one on each core."""
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda one: job(*one), jobs))


def try_digits(what, name, memory, size, seed, looks=1):
    shapes, shrink, _ = LEARNERS[what]
    return learn(name, memory, size, seed, shapes, pictures["digits"], DIGIT_STEPS, shrink, looks)


SETTINGS = [
    (what, name, memory, size)
    for what, (_, _, sizes) in LEARNERS.items()
    for name in ("Adam", "AMSGrad")
    for memory in (0.99, 0.999)
    for size in sizes
]
ends = side_by_side(try_digits, [(*one, seed) for one in SETTINGS for seed in (100, 101)])
tried = pd.DataFrame(
    [
        (*one, float(a[-1, 0] + b[-1, 0]) / 2)
        for one, a, b in zip(SETTINGS, ends[::2], ends[1::2], strict=True)
    ],
    columns=["what", "rule", "beta 2", "step size", "training loss"],
)
tried.pivot(index=["what", "rule", "beta 2"], columns="step size", values="training loss").round(
    4
).reset_index()
