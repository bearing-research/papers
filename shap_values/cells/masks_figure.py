# @name What each would take away
def draw_masks(number=0):
    plt.style.use("strata")
    shown = ("first DeepLIFT", "new DeepLIFT", "Kernel SHAP", "LIME")
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.6), layout="constrained")
    for line in axes:
        line[0].imshow(eights[number], cmap="gray_r")
    axes[0, 0].set_title("the digit", fontsize=9)
    axes[1, 0].set_visible(False)
    for column, name in enumerate(shown, 1):
        credit = credits[name][0, number]
        most = np.abs(credit).max()
        axes[0, column].imshow(credit, cmap="RdBu_r", vmin=-most, vmax=most)
        axes[0, column].set_title(name, fontsize=9)
        left, by = after_masking(credits[name])
        axes[1, column].imshow(left[0, number], cmap="gray_r")
        axes[1, column].set_title(f"masked, moves by {by[0, number]:.1f}", fontsize=9)
    for ax in axes.flat:
        ax.set_axis_off()
    return fig


draw_masks()
