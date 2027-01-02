# @name Maps of the small networks, before and after
# @timeout 7200
# For 200 pictures it was not taught: each map of the network taught on true labels, next to the
# map after wiping layers from the last one down, and next to that of the network taught on nonsense.
PICTURES = 200


def small_wiped(net, count, seed):
    """The last `count` layers redrawn, each as wide as it was."""
    out = list(net)
    for n in range(len(net) - count, len(net)):
        w, b = net[n]
        drawn = jax.random.truncated_normal(jax.random.key(seed + n), -2, 2, w.shape)
        out[n] = (w.std() * drawn / 0.88, jnp.zeros_like(b))
    return out


@jax.jit
def maps_of_small(net, x, asked):
    """`asked` is the class of each picture."""

    def rest(net_maps, guided=False):
        each = jnp.tile(asked, len(net_maps) // len(asked))
        return jnp.take_along_axis(small_top(net, net_maps, guided), each[:, None], 1)[:, 0]

    found = all_maps(
        lambda x, guided: small_body(net, x, guided), rest, x, jnp.zeros_like(x), jax.random.key(0)
    )

    def both(x):
        return rest(small_body(net, x, True), True)

    found["guided backpropagation"] = slope_of(both, x)
    found["guided GradCAM"] = found["guided backpropagation"] * found["GradCAM"]
    if net[0][0].shape[0] == 784:
        del found["GradCAM"], found["guided GradCAM"]
    return found


rows, small_found = [], {}
for name, parts in small_data.items():
    x, asked = jnp.asarray(parts["x test"][:PICTURES]), jnp.asarray(parts["y test"][:PICTURES])
    net = small_nets[name, "true"]
    others = {f"last {n} layers wiped": small_wiped(net, n, 1) for n in range(1, 5)}
    others["taught on nonsense"] = small_nets[name, "dealt out by chance"]
    small_found[name, "true"] = first = {
        how: np.asarray(marks) for how, marks in maps_of_small(net, x, asked).items()
    }
    for case, other in others.items():
        then = {how: np.asarray(marks) for how, marks in maps_of_small(other, x, asked).items()}
        small_found[name, case] = then
        for how in first:
            pairs = list(zip(first[how], then[how], strict=True))
            rows.append(
                {
                    "pictures": name,
                    "case": case,
                    "map": how,
                    "with signs": np.mean([alike(a, b, True) for a, b in pairs]),
                    "without": np.mean([alike(a, b, False) for a, b in pairs]),
                }
            )
small_runs = pd.DataFrame(rows)
small_runs.set_index(["pictures", "map", "case"]).unstack("case")
