# @name One step, or forty
plt.style.use("strata")
EACH = np.array([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3])


def by_size(network, x, y):
    ways = {"one step": fast_sign, "forty small steps": small_steps}
    return {
        way: [fooled(network, attack(network, x, y, eps), y)[0] for eps in EACH]
        for way, attack in ways.items()
    }


drawn = ["dropout alone", "trained on attacks"]
curves = side_by_side(
    by_size,
    [(kind[n], test_x[:1000], test_y[:1000]) for kind in (maxouts, defended) for n in range(2)],
)
fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
for i, (ax, kind) in enumerate(zip((left, right), drawn, strict=True)):
    for way, color, style in (("one step", "C0", "-"), ("forty small steps", "C1", "--")):
        mean = np.mean([curve[way] for curve in curves[2 * i : 2 * i + 2]], axis=0)
        ax.plot(EACH, mean, style, color=color, marker="o", label=way)
    ax.set_title(kind)
    ax.set_xlabel("how far every pixel may move")
left.set_ylabel("wrong, %")
left.legend(loc="lower right")
fig.tight_layout()
fig
