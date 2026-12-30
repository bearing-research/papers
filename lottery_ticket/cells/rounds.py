# @name Train, prune, go back to the first weights, and again
# @loop max_iter=16 carry=rounds
# @timeout 3600
TRIALS = {"digits": range(5), "clothes": range(3)}
LAST = {"digits": 15, "clothes": 9}
number = len({done["round"] for done in rounds})
earlier = {
    (done["pictures"], done["trial"]): done for done in rounds if done["round"] == number - 1
}


def one_round(name, trial, parts, masks):
    """Train what is left of the network from its first weights, then take more of it away."""
    keep = as_places(masks) if masks else [np.arange(w * h) for w, h in SHAPES]
    seen, last = train(first_weights(trial), keep, parts, STEPS, seed=[trial, number])
    return {
        "pictures": name,
        "trial": trial,
        "round": number,
        "left, %": share_left(keep),
        **seen,
        "keep": as_masks(keep),
        "next": as_masks(after_a_round(keep, last)),
        # Pruning once goes by the whole network's last weights.
        "last": last if number == 0 and name == "digits" else None,
    }


jobs = []
for name in ("digits", "clothes"):
    if number <= LAST[name]:
        parts = ready(pictures[name])
        for trial in TRIALS[name]:
            before = earlier.get((name, trial))
            jobs.append((name, trial, parts, before and before["next"]))
rounds = rounds + side_by_side(one_round, jobs)
