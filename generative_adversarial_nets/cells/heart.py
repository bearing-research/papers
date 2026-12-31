# @name How far is the nearest digit it learned from?
makes = [list(digit_games[game][0].values())[-1][:2000] for game in STARTED]
near_new = np.asarray(nearest(new_pictures[:2000], learned)[0])
near_made = [np.asarray(nearest(some, learned)[0]) for some in makes]
heart = pd.DataFrame(
    [{"pictures": "new real digits", "distance to the nearest": np.median(near_new)}]
    + [
        {"pictures": f"made, {game}", "distance to the nearest": np.median(near)}
        for game, near in zip(STARTED, near_made, strict=True)
    ]
)
heart["times that of new ones"] = heart["distance to the nearest"] / np.median(near_new)
heart["closer than 1 in 100 new ones, %"] = [
    100 * (near < np.quantile(near_new, 0.01)).mean() for near in (near_new, *near_made)
]
heart.round(2)
