# @name The words with the most weight
plt.style.use("strata")


def draw_words(posts_words):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax, (name, rows) in zip(axes, posts_words.groupby("posts", sort=False), strict=True):
        side = np.where(rows["speaks for"] == "Christianity", 1, -1)
        ax.barh(
            rows["word"], side * rows["weight"], height=0.6, color=np.where(side > 0, "C0", "C1")
        )
        ax.axvline(0, color="0.5", lw=1)
        ax.invert_yaxis()
        ax.set_title(f"posts, {name}")
        ax.set_xlabel("speaks for atheism   |   speaks for Christianity")
    return fig


draw_words(posts_words)
