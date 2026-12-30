# @name Where the forest is ahead, and where it is not
plt.style.use("strata")
everything = pd.concat([compared, more_compared])
ordered = everything.sort_values("isolation forest")
fig, ax = plt.subplots(figsize=(8, 8.6))
places = np.arange(len(ordered))
for name, marker, color in (("distance", "s", "C1"), ("histograms", "^", "C2")):
    ax.plot(ordered[name], places, marker, color=color, ms=5, label=name, alpha=0.85)
ax.plot(ordered["isolation forest"], places, "o", color="C0", ms=7, label="isolation forest")
ax.axvline(0.5, color="0.6", lw=1, ls="--")
ax.set_yticks(places, [f"{n} *" if n in compared.index else n for n in ordered.index], fontsize=8)
ax.set_xlabel("area under the curve (* in the paper; dashed: no better than chance)")
ax.legend(loc="lower right")
fig.tight_layout()
fig
