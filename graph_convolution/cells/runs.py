# @name Train the seven models
# @timeout 1800
import os
from concurrent.futures import ThreadPoolExecutor

RUNS = 10  # for each model, network and way to split
SPLITS = 100  # random splits for the paper's own model, which the headline rests on
GCN = "Renormalization trick"
MODELS = [
    "Chebyshev filter, K=3",
    "Chebyshev filter, K=2",
    "1st-order model",
    "Single parameter",
    "Renormalization trick",
    "1st-order term only",
    "Multi-layer perceptron",
]


def one_run(job):
    model, name, split, seed = job
    g = graphs[name]
    papers = (
        random_split(g["label"], seed)
        if split == "random"
        else (g["train"], g["validation"], g["test"])
    )
    return *job, *train(g["words"], matrices[name, model], g["label"], papers, seed)


matrices = {(d, m): propagation(g["links"], m) for d, g in graphs.items() for m in MODELS}
jobs = [
    (model, name, split, seed)
    for seed in range(RUNS)
    for split in ("the paper's", "random")
    for name in graphs
    for model in MODELS
]
jobs += [(GCN, name, "random", seed) for seed in range(RUNS, SPLITS) for name in graphs]
with ThreadPoolExecutor(os.cpu_count()) as pool:
    results = list(pool.map(one_run, jobs))
runs = pd.DataFrame(results, columns=["model", "dataset", "split", "seed", "accuracy", "epochs"])
runs
