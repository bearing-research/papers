# @name How many films unseen to each film seen?
# @timeout 7200
unseen_rows = []
for unseen in (1, 2, 4, 6, 8):
    halves = [
        taught(begin(key, 16, *parts), 0.001, unseen=unseen)[0]
        for key, parts in zip(jax.random.split(jax.random.key(16), 2), ((True, None), (False, 3)))
    ]
    *_, judged_ = taught(joined(*halves), 0.01, most=10, adam=False, unseen=unseen)
    unseen_rows.append({"unseen": unseen, "hits": judged_[0], "gain": judged_[1]})
unseen_table = pd.DataFrame(unseen_rows)
unseen_table.round(3)
