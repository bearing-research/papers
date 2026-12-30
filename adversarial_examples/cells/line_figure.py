# @name Ten scores on the attack's line
plt.style.use("strata")
one = some[1]
score, seen = scores(shown, test_x[[one]])
_, slope = slopes(shown, seen, push(score, test_y[[one]]))
sizes = np.linspace(-1, 1, 201)
path = scores(shown, test_x[[one]] + sizes[:, None].astype("f4") * np.sign(slope))[0]
fig, ax = plt.subplots(figsize=(8, 4.4))
for digit in range(10):
    right = digit == test_y[one]
    ax.plot(
        sizes,
        path[:, digit],
        color="C0" if right else "0.65",
        lw=2.4 if right else 1.2,
        zorder=2 + right,
    )
ax.axvspan(-EPS, EPS, color="C1", alpha=0.12, lw=0)
ax.text(
    -0.3,
    path[70, test_y[one]] + 9,
    f"the right answer, {test_y[one]}",
    color="C0",
    ha="right",
)
ax.set_xlabel("how far every pixel is moved (shaded: up to 0.25)")
ax.set_ylabel("score of each answer")
fig.tight_layout()
fig
