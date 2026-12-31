# @name Two latent variables, drawn as a map
from scipy.stats import norm

plt.style.use("strata")
two_size = best_size(by_bound, learn_x, 2)
two_on_the_way, _ = learn(by_bound, learn_x, new_x, 2, 2, two_size, looks=2)
two = two_on_the_way[-1]


def draw_map(weights, x, kind, across=16):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.4))
    mean = np.asarray(encode(weights, jnp.asarray(x))[0])
    for digit in range(10):
        left.scatter(*mean[kind == digit].T, s=4, alpha=0.5, color=plt.cm.tab10(digit), label=digit)
    below = {"loc": "upper center", "bbox_to_anchor": (0.5, -0.06)}
    left.legend(markerscale=4, ncols=10, columnspacing=0.8, handletextpad=0, **below)
    left.set_title("Where the encoder puts 5,000 new digits")
    # Evenly spread over the chance of each latent value, as in the paper.
    side = norm.ppf((np.arange(across) + 0.5) / across)
    z = np.array([(a, b) for b in side[::-1] for a in side])
    chance = jax.nn.sigmoid(layer(weights, "pixel", jnp.tanh(layer(weights, "draw", z))))
    tiles = np.asarray(chance).reshape(across, across, 28, 28).swapaxes(1, 2)
    right.imshow(tiles.reshape(28 * across, -1), cmap="gray_r")
    right.set_title("What the decoder draws there")
    right.set_axis_off()
    fig.tight_layout()
    return fig


draw_map(two, new_x[:5000], new_kind[:5000])
