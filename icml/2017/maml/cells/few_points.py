# @name A new wave from a few points
STEPS, NEW_WAVES = 10, 600
STEP_SIZES = (0.0003, 0.001, 0.003, 0.01, 0.02, 0.05)


@partial(jax.jit, static_argnums=(1, 3, 4))
def learning_curve(weights, shown, step, half=False, waves=NEW_WAVES, seed=1):
    """The error on whole new waves after each step, for each wave. With `half`, all points that it
    learns from lie to the right of the middle."""
    grid = jnp.linspace(-5, 5, 101)

    def one(key):
        which, points = jax.random.split(key)
        which = draw_waves(which, 1)[0]
        x = jax.random.uniform(points, (shown,), minval=0.0 if half else -5.0, maxval=5.0)

        def a_step(weights, _):
            wrong = (net(weights, grid) - wave(which, grid)) ** 2
            return adapted(weights, x, wave(which, x), step), (wrong.mean(), wrong[:50].mean())

        return jax.lax.scan(a_step, weights, None, STEPS + 1)[1]

    return jax.vmap(one)(jax.random.split(jax.random.key(seed), waves))


# Each start gets the size of its steps that does best after ten steps, on waves of their own.
def tuned(weights, shown, half=False):
    ends = {
        step: float(learning_curve(weights, shown, step, half, 300, seed=2)[0][:, -1].mean())
        for step in STEP_SIZES
    }
    return min(ends, key=lambda step: ends[step] if np.isfinite(ends[step]) else np.inf)


rows = []
for name, weights in starts.items():
    for shown, half in ((5, False), (10, False), (20, False), (10, True)):
        step = Taught().step if name == "learned to learn" else tuned(weights, shown, half)
        whole, left = learning_curve(weights, shown, step, half)
        rows += [
            {"start": name, "points": shown, "right half only": half, "size of steps": step}
            | {
                "steps": n,
                "error": float(whole[:, n].mean()),
                "left half": float(left[:, n].mean()),
            }
            for n in range(STEPS + 1)
        ]
curves = pd.DataFrame(rows)
new_waves = draw_waves(jax.random.key(3), NEW_WAVES)
grid = jnp.linspace(-5, 5, 101)
best_possible = np.mean(
    [
        float(error(oracle, jnp.column_stack([grid, jnp.broadcast_to(w, (101, 2))]), wave(w, grid)))
        for w in new_waves[:100]
    ]
)
shown_steps = curves[curves["steps"].isin([0, 1, 10])]
few = shown_steps.pivot_table(
    index=["points", "right half only", "start"], columns="steps", values="error"
)
few.columns = [f"error after {n} steps" for n in few.columns]
print(f"told the height and the shift: {best_possible:.3f}")
few.reset_index().round(2)
