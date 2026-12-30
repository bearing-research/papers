# @name Five ways to take a step
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits


# Each changes the weights `w` in place, given their gradient `g`, what it remembers of earlier
# steps, the step size and the count of steps so far. Nothing else about training differs.
def sgd(w, g, memory, size, t, momentum=0.9):
    """Gradient descent with Nesterov's momentum."""
    v = memory.setdefault("v", np.zeros_like(w))
    v *= momentum
    v -= size * g
    w += momentum * v - size * g


def adagrad(w, g, memory, size, t, eps=1e-8):
    """Divide by the root of all squared gradients so far, summed."""
    total = memory.setdefault("total", np.zeros_like(w))
    total += g * g
    w -= size * g / (np.sqrt(total) + eps)


def rmsprop(w, g, memory, size, t, decay=0.9, eps=1e-8):
    """Divide by the root of a running mean of squared gradients."""
    mean = memory.setdefault("mean", np.zeros_like(w))
    mean += (1 - decay) * (g * g - mean)
    w -= size * g / (np.sqrt(mean) + eps)


def adadelta(w, g, memory, size, t, decay=0.95, eps=1e-6):
    """Also multiply by the root of a running mean of squared steps."""
    mean = memory.setdefault("mean", np.zeros_like(w))
    steps = memory.setdefault("steps", np.zeros_like(w))
    mean += (1 - decay) * (g * g - mean)
    step = g * np.sqrt((steps + eps) / (mean + eps))
    steps += (1 - decay) * (step * step - steps)
    w -= size * step


def adam(w, g, memory, size, t, beta1=0.9, beta2=0.999, eps=1e-8, correct=True):
    """The paper's algorithm 1: running means of the gradient and of its square, each corrected
    for starting at zero."""
    m = memory.setdefault("m", np.zeros_like(w))
    v = memory.setdefault("v", np.zeros_like(w))
    m += (1 - beta1) * (g - m)
    v += (1 - beta2) * (g * g - v)
    if correct:
        size = size / (1 - beta1**t)
        w -= size * m / (np.sqrt(v / (1 - beta2**t)) + eps)
    else:
        w -= size * m / (np.sqrt(v) + eps)


METHODS = {
    "AdaGrad": (adagrad, {}),
    "RMSProp": (rmsprop, {}),
    "AdaDelta": (adadelta, {}),
    "SGD, momentum 0.9": (sgd, {"momentum": 0.9}),
    "SGD, momentum 0.99": (sgd, {"momentum": 0.99}),
    "Adam": (adam, {}),
}


def step_all(rule, weights, gradients, memory, size, t, block=32_768, **settings):
    """One step for every array of weights, in blocks that fit the processor's cache."""
    for n, (w, g) in enumerate(zip(weights, gradients, strict=True)):
        w, g = w.reshape(-1), g.reshape(-1)
        for at in range(0, len(w), block):
            part = slice(at, at + block)
            rule(w[part], g[part], memory.setdefault((n, at), {}), size, t, **settings)


def chances(scores):
    """Scores to the chance of each kind, along the last axis."""
    out = np.exp(scores - scores.max(axis=-1, keepdims=True))
    out /= out.sum(axis=-1, keepdims=True)
    return out


def side_by_side(do, jobs):
    """Do every job, as many at once as the machine has cores. Numbers that run over are
    expected here: some step sizes are too large on purpose."""

    def quietly(job):
        with np.errstate(all="ignore"):
            return do(job)

    with threadpool_limits(1), ThreadPoolExecutor(os.cpu_count()) as pool:
        return list(pool.map(quietly, jobs))
