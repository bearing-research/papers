# @name One draw or ten
# @timeout 3600
def with_draws(draws):
    return lambda weights, x, key: -bound(weights, x, key, draws).mean()


draw_size = best_size(by_bound, learn_x, 20)


def one_count(count):
    return learn(with_draws(count), learn_x, 20, 2, draw_size, looks=10)[1].assign(draws=count)


draws = pd.concat(side_by_side(one_count, (1, 10)), ignore_index=True)
draws.pivot(index="millions", columns="draws", values="new").reset_index().round(1)
