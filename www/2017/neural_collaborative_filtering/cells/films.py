# @name Who rated what
# @fetch seen_file https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/4aab159e81c44b062c091bdaed0ab54ac632371f/Data/ml-1m.train.rating
# @fetch left_out_file https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/4aab159e81c44b062c091bdaed0ab54ac632371f/Data/ml-1m.test.negative
import numpy as np
import pandas as pd

seen_all = pd.read_csv(seen_file, sep="\t", header=None).to_numpy()[:, :2].astype(np.int32)
left_out = pd.read_csv(left_out_file, sep="\t", header=None)
people, films = (int(n) + 1 for n in seen_all.max(0))
pair = left_out[0].str.strip("()").str.split(",", expand=True).astype(int).to_numpy()
# For each person, in this order: the film they rated last, and 99 they never rated.
to_rank = np.c_[pair[:, 1], left_out.iloc[:, 1:].to_numpy()].astype(np.int32)
films = max(films, int(to_rank.max()) + 1)

ever = np.zeros((people, films), bool)
ever[seen_all[:, 0], seen_all[:, 1]] = True
ever[np.arange(people), to_rank[:, 0]] = True


def held_back(rng):
    """One more film of each person, to choose settings by, with 99 others. Nobody learns from it."""
    order = rng.permutation(len(seen_all))
    _, first = np.unique(seen_all[order, 0], return_index=True)
    others = np.stack([rng.choice(np.flatnonzero(~row), 99, replace=False) for row in ever])
    mine = order[first]
    return mine, np.c_[seen_all[mine, 1], others].astype(np.int32)


mine, to_choose = held_back(np.random.default_rng(0))
seen = np.delete(seen_all, mine, axis=0)
# What the learning may know. Films "not rated" are drawn with this alone, as in the authors' code:
# to spare the film left out would give it away.
known = np.zeros_like(ever)
known[seen[:, 0], seen[:, 1]] = True
pd.DataFrame({"people": [people], "films": [films], "ratings to learn from": [len(seen)]})
