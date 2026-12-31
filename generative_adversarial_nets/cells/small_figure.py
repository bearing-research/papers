# @name Real and made, side by side
def draw_small(start=0):
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), layout="constrained")
    looks = (0, 4, 19)
    line = jnp.linspace(-6, 5, 400)[:, None]
    makers, judges, _ = small_games["hills"]
    for ax, look in zip(axes, looks, strict=False):
        maker, net = (jax.tree.map(lambda w, k=look: w[start, k], one) for one in (makers, judges))
        ax.plot(line, hills_density(line[:, 0]), color="0.3", ls=":", label="real")
        made = make(POINTS, maker, jax.random.key(7), 50000)[:, 0]
        ax.hist(np.asarray(made), 120, (-6, 5), density=True, alpha=0.5, label="made")
        ax.plot(line, jax.nn.sigmoid(judge(POINTS, net, line)), color="C1", label="the judge says")
        ax.set_ylim(0, 1)
        ax.set_title(f"after {(look + 1) * POINTS.rounds // 20:,} rounds")
    maker = jax.tree.map(lambda w: w[start, -1], small_games["moons"][0])
    for some, name in (
        (moons(jax.random.key(8), 1500), "real"),
        (make(POINTS, maker, jax.random.key(9), 1500), "made"),
    ):
        axes[3].plot(some[:, 0], some[:, 1], ".", ms=2, color="0.6" if name == "real" else "C0")
    axes[3].set_title("moons: real gray, made blue")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    return fig


plt.style.use("strata")
draw_small()
