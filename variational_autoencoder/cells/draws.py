# @name One draw or ten
# @timeout 3600
def with_draws(draws):
    return lambda weights, x, key: -bound(weights, x, key, draws).mean()


draw_size = best_size(by_bound, learn_x, 20)


def one_count(count, seed):
    path = learn(with_draws(count), learn_x, new_x, 20, 5, draw_size, looks=10, seed=seed)[1]
    return path.assign(draws=count, start=seed)


draws = pd.concat(side_by_side(one_count, (10, 10, 1, 1), (0, 1, 0, 1)), ignore_index=True)
draws_table = draws.pivot(index="millions", columns=["draws", "start"], values="new")
draws_table.columns = [f"{count}, start {seed + 1}" for count, seed in draws_table.columns]
draws_table.reset_index().round(1)
