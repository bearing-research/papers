# @name What the films turn into
def draw_films():
    plt.style.use("strata")
    fig = plt.figure(figsize=(14, 5), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1, 2))
    swing = np.hypot(*films[0]["state"][:TEST_FILMS, 0].T)
    which = int(swing.argmax())
    for axis, moment in zip(top.subplots(1, 12), range(0, 36, 3), strict=True):
        axis.imshow(films[0]["now"][which, moment, : SIDE**2].reshape(SIDE, SIDE), cmap="gray")
        axis.set(xticks=[], yticks=[], title=f"{moment}")
    left, right = bottom.subplots(1, 2)
    truth = films[0]["state"][which]
    for name in ("direct", "Hamiltonian", "true"):
        state = truth if name == "true" else film_paths[name, 0][which]
        left.plot(np.degrees(state[:, 0]), color=COLORS[name], label=name)
        right.plot(energy_in_film(state), color=COLORS[name])
    left.set(
        title="Angle, foretold from the first pair of pictures", xlabel="picture", ylim=(-60, 45)
    )
    right.set(title="Energy", xlabel="picture", ylim=0)
    left.legend(loc="lower center", ncols=3)
    return fig


draw_films()
