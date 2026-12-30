# @name The methods it is compared with
import os

from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors


def same_spread(table):
    """Every column with average 0 and standard deviation 1, so that none counts for more."""
    spread = table.std(axis=0)
    return (table - table.mean(axis=0)) / np.where(spread > 0, spread, 1)


def distance(table, near=5, jobs=-1, search="auto"):
    """The average distance to the five nearest other rows, as ORCA has it."""
    model = NearestNeighbors(n_neighbors=near, n_jobs=jobs, algorithm=search)
    return model.fit(same_spread(table)).kneighbors()[0].mean(axis=1)


def density(table):
    """LOF: how much emptier it is around a row than around its ten nearest neighbors."""
    model = LocalOutlierFactor(n_neighbors=10, n_jobs=-1).fit(same_spread(table))
    return -model.negative_outlier_factor_


def random_forest(table, seed=0):
    """A forest that learns to tell the table from rows made up at random. An anomaly seldom ends up
    in the same leaf as other rows."""
    draw = np.random.default_rng(seed)
    made_up = draw.uniform(table.min(axis=0), table.max(axis=0), table.shape)
    model = RandomForestClassifier(100, random_state=seed)
    model.fit(np.vstack([table, made_up]), np.repeat([1, 0], len(table)))
    leaves = model.apply(table)
    together = (leaves[:, None] == leaves[None]).mean(axis=2)
    return 1 / (together**2).sum(axis=1)


def histograms(table, bins=10):
    """No trees and no distances: how rare a row's value is in each column alone, added up."""
    score = np.zeros(len(table))
    for column in table.T:
        count, edges = np.histogram(column, bins)
        score -= np.log(count[np.clip(np.digitize(column, edges[1:-1]), 0, bins - 1)] / len(table))
    return score


def library(table, seed, learn_from=None, rows=ROWS, trees=TREES):
    """scikit-learn's version of the forest above, faster where a tree has many rows."""
    learn_from = table if learn_from is None else learn_from
    model = IsolationForest(n_estimators=trees, max_samples=min(rows, len(learn_from)))
    return -model.set_params(random_state=seed).fit(learn_from).score_samples(table)


def side_by_side(function, jobs):
    """Run the jobs on every core, one thread each."""
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=os.cpu_count())(delayed(function)(*job) for job in jobs)


SEEDS = range(10)


def forest_auc(table, odd, seed, method=isolation, **options):
    return auc(method(table, seed, **options), odd)
