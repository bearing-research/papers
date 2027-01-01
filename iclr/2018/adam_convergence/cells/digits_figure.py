# @name Digits and photos, step by step
def draw_curves():
    plt.style.use("strata")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", sharex="col")
    sets = [("logistic regression", curves), ("a network", curves), ("photos", photo_curves)]
    for column, (what, some) in enumerate(sets):
        for rule, color in (("Adam", "C1"), ("AMSGrad", "C0")):
            seen = np.array([one for (w, r, _), one in some.items() if (w, r) == (what, rule)])
            last = PHOTO_STEPS if what == "photos" else DIGIT_STEPS
            steps = np.linspace(0, last, seen.shape[1] + 1)[1:]
            for row in range(2):
                axes[row, column].plot(steps, seen[:, :, row].mean(axis=0), color=color, label=rule)
        name = {"photos": "photos, a small network"}.get(what, f"digits, {what}")
        axes[0, column].set_title(name)
        axes[1, column].set_xlabel("step")
    axes[0, 0].set_ylabel("training loss")
    axes[1, 0].set_ylabel("loss on new pictures")
    axes[0, 0].legend()
    return fig


draw_curves()
