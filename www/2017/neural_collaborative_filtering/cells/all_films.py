# @name Ranked among all films
# @timeout 3600
def among_all(way, factors):
    """Hits and gain when the film left out is ranked among every film the person never rated."""
    everyone, every = np.arange(people)[:, None], np.arange(films)
    if (way, factors) in products:
        mine, theirs, tilt = products[way, factors]
        scores = mine @ theirs.T + tilt[every]
    else:
        net = networks[way, factors]
        scores = np.concatenate(
            [
                score(net, *(jnp.asarray(x) for x in np.broadcast_arrays(some, every)))
                for some in np.array_split(everyone, 20)
            ]
        )
    own = np.take_along_axis(scores, to_rank[:, :1], 1)
    place = ((scores > own) & ~ever).sum(1) + ((scores == own) & ~ever).sum(1) // 2
    hit = place < 10
    return float(hit.mean()), float((hit / np.log2(place + 2)).mean())


all_rows = [
    {"way": way, "factors": factors, "hits": hits, "gain": gain}
    for way, factors in by_size[["way", "factors"]].itertuples(index=False)
    for hits, gain in [among_all(way, factors)]
]
among_table = pd.DataFrame(all_rows)
among_table.pivot_table(index="way", columns="factors", values="hits").round(3).reset_index()
