# @name Countries and their capitals, seen from their largest differences
PAIRS = """
china beijing russia moscow japan tokyo turkey ankara poland warsaw germany berlin france paris
italy rome greece athens spain madrid portugal lisbon egypt cairo iran tehran austria vienna
""".split()
LOWER = "ankara warsaw japan poland italy".split()
number = {name: n for n, name in enumerate(plain.words)}
places = vectors["5 false words"][[number[name] for name in PAIRS]]
places = places - places.mean(axis=0)
flat = places @ np.linalg.svd(places, full_matrices=False)[2][:2].T
plt.style.use("strata")
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax.plot(flat[:, 0].reshape(-1, 2).T, flat[:, 1].reshape(-1, 2).T, color="0.75", lw=1.5, zorder=1)
for start, color, kind in ((0, "C0", "country"), (1, "C1", "capital")):
    ax.scatter(*flat[start::2].T, color=color, s=30, label=kind, zorder=2)
for name, (x, y) in zip(PAIRS, flat, strict=True):
    # Countries to the left of their points and capitals to the right, or below where two are close.
    side, down = (-6, "right") if name in PAIRS[::2] else (6, "left"), name in LOWER
    ax.annotate(
        name.title(), (x, y), xytext=(side[0], -9 if down else 2), textcoords="offset points",
        fontsize=9, ha=side[1],
    )  # fmt: skip
ax.margins(0.1)
ax.set(xticks=[], yticks=[])
ax.legend()
fig
