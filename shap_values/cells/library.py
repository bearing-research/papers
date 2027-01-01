# @name Next to the authors' own library
import shap


def next_to_library(name):
    """The library's exact way for trees, with the same single reference, and its Kernel SHAP."""
    tree, typical, rows = TREES[name]
    ours = np.array([true_values(tree, typical, row) for row in rows])
    for_trees = shap.TreeExplainer(tree, typical[None], feature_perturbation="interventional")
    began = perf_counter()
    theirs = for_trees.shap_values(rows, check_additivity=False)
    exact_time = (perf_counter() - began) / len(rows)
    began = perf_counter()
    for row in rows:
        kernel_shap(game_of(tree, typical, row), len(row), 1000, np.random.default_rng(0), few=True)
    return {
        "tree": name,
        "largest difference from ours": np.abs(theirs - ours).max(),
        "library, exact, ms a row": 1000 * exact_time,
        "our Kernel SHAP with 1,000 runs, ms a row": 1000 * (perf_counter() - began) / len(rows),
    }


library = pd.DataFrame([next_to_library(name) for name in TREES])
library
