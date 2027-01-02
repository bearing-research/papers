# @name The same small networks with something changed
# @timeout 3600
LOOKED_AT = [3, 7, 9, 15]


def changed(kind, ticket, whole):
    """The first weights and the places of a network as small as this winning ticket."""
    trial, keep = ticket["trial"], as_places(ticket["keep"])
    draw = np.random.default_rng([trial, ticket["round"], KINDS.index(kind)])
    first = first_weights(trial)
    fresh = first_weights([trial, ticket["round"], KINDS.index(kind)])
    if kind == "new first weights":
        first = fresh
    elif kind == "only the signs":
        first = [np.sign(old) * np.abs(new) for old, new in zip(first, fresh, strict=True)]
    elif kind == "random places":
        keep = [
            np.sort(draw.choice(w * h, len(places), replace=False))
            for places, (w, h) in zip(keep, SHAPES, strict=True)
        ]
    elif kind == "as many for each pixel":
        # Each pixel, or neuron, has as many weights as in the ticket, to neurons at random.
        mixed = []
        for places, (wide, high) in zip(keep, SHAPES, strict=True):
            mask = np.zeros((wide, high), bool)
            mask.ravel()[places] = True
            mixed.append(np.flatnonzero(draw.permuted(mask, axis=1)))
        keep = mixed
    elif kind == "pruned once":
        everything = [np.arange(w * h) for w, h in SHAPES]
        keep = without_smallest(everything, whole["last"], [len(places) for places in keep])
    return first, keep


def one_other(kind, ticket, whole, parts):
    first, keep = changed(kind, ticket, whole)
    seed = [ticket["trial"], ticket["round"], 1 + KINDS.index(kind)]
    seen, _ = train(first, keep, parts, STEPS, seed=seed)
    return {
        "network": kind,
        "trial": ticket["trial"],
        "round": ticket["round"],
        "left, %": share_left(keep),
        **seen,
    }


KINDS = [
    "new first weights",
    "only the signs",
    "random places",
    "as many for each pixel",
    "pruned once",
]
on_digits = [done for done in rounds if done["pictures"] == "digits"]
wholes = {done["trial"]: done for done in on_digits if done["round"] == 0}
parts = ready(pictures["digits"])
others = side_by_side(
    one_other,
    [
        (kind, ticket, wholes[ticket["trial"]], parts)
        for ticket in on_digits
        if ticket["round"] in LOOKED_AT
        for kind in KINDS
    ],
)
