# @name One number, pushed the wrong way
import numba
import numpy as np
import pandas as pd

RULES = ("Adam", "AMSGrad", "AdamNC")


@numba.njit
def walk(rule, slopes, memory, size, corrected=False, looks=1000):
    """One number between -1 and 1, moved by 0 Adam, 1 AMSGrad or 2 AdamNC. Each slope is what the
    loss rises with the number, so the best place is -1 if they add up to more than 0. Gives where
    the number is, and the average regret: how much worse it did than -1 would have."""
    x, mean, square, largest, lost = 1e-9, 0.0, 0.0, 0.0, 0.0
    steps = len(slopes)
    places, regrets = np.empty(looks), np.empty(looks)
    every = steps // looks
    for t in range(1, steps + 1):
        slope = slopes[t - 1]
        lost += slope * (x + 1)
        keep = 1 - 1 / t if rule == 2 else memory
        mean = 0.9 * mean + 0.1 * slope
        square = keep * square + (1 - keep) * slope**2
        largest = max(largest, square)
        by = largest if rule == 1 else square
        step = size / t**0.5
        if corrected:
            step *= (1 - memory**t) ** 0.5 / (1 - 0.9**t)
        x = min(1.0, max(-1.0, x - step * mean / by**0.5))
        if t % every == 0:
            places[t // every - 1], regrets[t // every - 1] = x, lost / t
    return places, regrets


def in_turn(steps):
    """A slope of 1010 once in 101 steps, and -10 in the others. They add up to +10."""
    return np.where(np.arange(1, steps + 1) % 101 == 1, 1010.0, -10.0)


def by_chance(steps, seed):
    """The same, but the large slope comes at random, once in a hundred steps on average."""
    return np.where(np.random.default_rng(seed).random(steps) < 0.01, 1010.0, -10.0)
