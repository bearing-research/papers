# @name What it makes
def draw_digits(game, count=10):
    """Fair draws, not picked: made digits over the nearest one that it learned from."""
    plt.style.use("strata")
    fig, axes = plt.subplots(4, count, figsize=(count, 4.4))
    made = digit_games[game][0]
    last = made[DIGITS.rounds][:count]
    rows = {f"after {rounds:,} rounds": some[:count] for rounds, some in list(made.items())[:2]}
    rows |= {
        "at the end": last,
        "nearest it learned": learned[np.asarray(nearest(last, learned)[1])],
    }
    for line, (name, some) in zip(axes, rows.items(), strict=True):
        for ax, one in zip(line, some, strict=True):
            ax.imshow(one.reshape(28, 28), cmap="gray_r")
            ax.set_axis_off()
        line[0].set_title(name, loc="left", fontsize=9)
    fig.tight_layout()
    return fig


draw_digits("long game")
