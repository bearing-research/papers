# @name More work between rounds, fewer rounds
def draw_rounds():
    plt.style.use("strata")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for axis, how in zip(axes, holds, strict=True):
        some = setting_runs[setting_runs["digits"] == how].sort_values("steps a round")
        axis.loglog(some["steps a round"], some["rounds"], "o-", color="#3b82f6", label="here")
        axis.loglog(
            some["steps a round"], some["the paper"], "s--", color="0.55", label="the paper"
        )
        needed, _ = pushed[how]
        axis.axhline(needed, color="#c2410c", lw=1.5, ls=":", label="one step a round, with a push")
        axis.set(title=f"Digits {how}", xlabel="steps a client takes in a round")
    axes[0].set_ylabel("rounds to 97%")
    axes[0].legend()
    return fig


draw_rounds()
