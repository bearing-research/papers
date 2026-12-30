# @name What the network sees
import matplotlib.pyplot as plt

plt.style.use("strata")
shown = maxouts[0]
some = [int(np.flatnonzero(test_y == digit)[0]) for digit in (3, 4, 7, 8)]
moved = fast_sign(shown, test_x[some], test_y[some])
fig, axes = plt.subplots(2, 4, figsize=(8, 4.6))
for row, images in zip(axes, (test_x[some], moved), strict=True):
    chance = chances(scores(shown, images)[0])
    for ax, image, given in zip(row, images, chance, strict=True):
        ax.imshow(image.reshape(28, 28), cmap="gray_r", vmin=-EPS, vmax=1 + EPS)
        ax.set_title(f"\u201c{given.argmax()}\u201d, {given.max():.1%} sure", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
axes[0, 0].set_ylabel("as it is")
axes[1, 0].set_ylabel("attacked")
fig.tight_layout()
fig
