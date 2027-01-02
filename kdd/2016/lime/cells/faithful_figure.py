# @name Words found, next to the paper's
import matplotlib.pyplot as plt

plt.style.use("strata")
PAPER_RECALL = {  # its figures 6 and 7
    ("books", "sparse regression"): {"random": 17.4, "parzen": 72.8, "greedy": 64.3, "LIME": 92.1},
    ("books", "decision tree"): {"random": 20.6, "parzen": 78.9, "greedy": 37.0, "LIME": 97.0},
    ("DVDs", "sparse regression"): {"random": 19.2, "parzen": 60.8, "greedy": 63.4, "LIME": 90.2},
    ("DVDs", "decision tree"): {"random": 17.4, "parzen": 80.6, "greedy": 47.6, "LIME": 97.8},
}
mean_recall = recalls.drop(columns="review").groupby(["reviews of", "model"], sort=False).mean()


def draw_recall(mean_recall):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True, layout="constrained")
    ways = [w for w in mean_recall.columns if w != "LIME has none"][::-1]
    for ax, key in zip(axes.flat, PAPER_RECALL, strict=True):
        ax.barh(ways, mean_recall.loc[key, ways], height=0.6)
        paper = PAPER_RECALL[key]
        ax.plot(list(paper.values()), list(paper), "D", color="C1")
        ax.set_title(f"{key[0]}, {key[1]} (diamonds: the paper)")
        ax.set_xlim(0, 105)
    for ax in axes[1]:
        ax.set_xlabel("words the model used that were found, %")
    return fig


draw_recall(mean_recall)
