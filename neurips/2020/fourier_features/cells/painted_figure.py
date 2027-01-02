# @name What the networks paint
def draw_painted():
    plt.style.use("strata")
    hows = list(dict.fromkeys(painted_runs["the network sees"]))
    fig, axes = plt.subplots(3, len(hows) + 1, figsize=(13, 8), layout="constrained")
    first = {
        "photos": all_pictures["photos"][TO_SCORE[0]],
        "text": all_pictures["text"][TO_SCORE[0]],
        "heads": heads[HEADS_TO_SCORE[0]],
    }
    for line, (kind, truth) in zip(axes, first.items(), strict=True):
        for axis, how in zip(line, [*hows, None], strict=True):
            said = truth if how is None else scans[how] if kind == "heads" else paintings[kind, how]
            look = {"cmap": "gray", "vmax": 0.5} if kind == "heads" else {}
            axis.imshow(np.clip(said, 0, 1), vmin=0, **look)
            axis.set(xticks=[], yticks=[])
            if kind == "photos":
                axis.set_title(how or "the truth")
            if how:
                truth_there = truth if kind == "heads" else truth[1::2, 1::2]
                there = said if kind == "heads" else said[1::2, 1::2]
                axis.set_xlabel(f"{score_of(there, truth_there):.1f}")
    return fig


draw_painted()
