# @name A solver, and the way back through it
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

# Dormand and Prince's method: seven looks at the slope give a step, and a second opinion on it.
AT = (0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1)
MIX = (
    (),
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
DOUBT = (71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)


def plus(state, weights, slopes, size):
    return jax.tree.map(
        lambda s, *k: s + size * sum(w * one for w, one in zip(weights, k, strict=True) if w),
        state,
        *slopes,
    )


def solve(slope, state, begin, end, tolerance, *given):
    """Follow `slope(state, time, *given)` from one time to another, with steps as long as the
    tolerance allows. Gives the end, and how often the slope was asked for. An end that cannot be
    reached, as the numbers ran away, is not a number."""
    span = end - begin
    sizes = sum(leaf.size for leaf in jax.tree.leaves(state))

    def one_step(now):
        state, first, done, size, looks = now
        size = jnp.minimum(size, 1 - done)
        slopes = [first]
        for at, mix in zip(AT[1:], MIX[1:], strict=True):
            there = plus(state, mix, slopes, size * span)
            slopes.append(slope(there, begin + (done + at * size) * span, *given))
        doubt = plus(jax.tree.map(jnp.zeros_like, state), DOUBT, slopes, size * span)
        share = jax.tree.map(
            lambda d, a, b: ((d / (tolerance * (1 + jnp.maximum(abs(a), abs(b))))) ** 2).sum(),
            doubt,
            state,
            there,
        )
        off = jnp.sqrt(sum(jax.tree.leaves(share)) / sizes)
        good = off <= 1
        pick = partial(jnp.where, good)
        grow = jnp.clip(0.9 * (off + 1e-10) ** -0.2, 0.2, 10.0)
        return (
            jax.tree.map(pick, there, state),
            jax.tree.map(pick, slopes[-1], first),
            jnp.where(good, done + size, done),
            size * grow,
            looks + 6,
        )

    first = slope(state, begin, *given)
    start = (state, first, 0.0, 0.1, 1)
    end_state, _, done, _, looks = jax.lax.while_loop(
        lambda now: (now[2] < 1 - 1e-6) & jnp.isfinite(now[3]), one_step, start
    )
    there = done >= 1 - 1e-6
    return jax.tree.map(lambda leaf: jnp.where(there, leaf, jnp.nan), end_state), looks


def backward(slope, end_state, pull, begin, end, tolerance, given):
    """The paper's way back: run the state back in time, and along with it what the loss gains
    from each of its numbers and from each weight. Nothing of the way there is kept."""

    def back(now, time, given):
        state, pull, _ = now
        change, undo = jax.vjp(lambda s, g: slope(s, time, *g), state, given)
        by_state, by_given = undo(pull)
        return change, jax.tree.map(jnp.negative, by_state), jax.tree.map(jnp.negative, by_given)

    still = jax.tree.map(jnp.zeros_like, given)
    (_, pull, by_given), looks = solve(back, (end_state, pull, still), end, begin, tolerance, given)
    return pull, by_given, looks


def flow(slope, state, begin, end, tolerance, given):
    """As `solve`, with slopes of its own found by `backward`."""

    @jax.custom_vjp
    def run(state, given):
        return solve(slope, state, begin, end, tolerance, *given)[0]

    def there(state, given):
        last = run(state, given)
        return last, (last, given)

    def back(kept, pull):
        last, given = kept
        return backward(slope, last, pull, begin, end, tolerance, given)[:2]

    run.defvjp(there, back)
    return run(state, given)


def even_steps(slope, state, begin, end, steps, *given):
    """The classic Runge-Kutta method with so many steps of one length. JAX can go back through
    it step by step."""
    size = (end - begin) / steps

    def one(state, number):
        time = begin + number * size
        a = slope(state, time, *given)
        b = slope(plus(state, (1,), [a], size / 2), time + size / 2, *given)
        c = slope(plus(state, (1,), [b], size / 2), time + size / 2, *given)
        d = slope(plus(state, (1,), [c], size), time + size, *given)
        return plus(state, (1 / 6, 1 / 3, 1 / 3, 1 / 6), [a, b, c, d], size), None

    return jax.lax.scan(one, state, jnp.arange(steps))[0]


def turning(state, time, speed):
    """A point that goes round. After a time of 1 it has turned by `speed`, which checks it all."""
    return jnp.stack([-state[1], state[0]]) * speed


def first_at_the_end(speed, tolerance):
    return flow(turning, jnp.array([1.0, 0.0]), 0.0, 1.0, tolerance, (speed,))[0]


rows = []
for tolerance in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
    speed = 6.0
    there, looks = solve(turning, jnp.array([1.0, 0.0]), 0.0, 1.0, tolerance, speed)
    rows.append(
        {
            "tolerance": tolerance,
            "off by": float(abs(there[0] - jnp.cos(speed))),
            "its slope off by": float(
                abs(jax.grad(first_at_the_end)(speed, tolerance) + jnp.sin(speed))
            ),
            "looks at the slope": int(looks),
        }
    )
pd.DataFrame(rows)
