# @name Occupations, from he to she
import matplotlib.pyplot as plt

plt.style.use("strata")


def draw_jobs(leans, names):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), width_ratios=(1, 1.15))
    news = leans[names[0]][leans["by definition"].abs() < 0.5].dropna().sort_values()
    ends = pd.concat([news[:10], news[-10:]])
    left.barh(range(20), ends, color=["C1"] * 10 + ["C0"] * 10)
    left.set_yticks(range(20), [w.replace("_", " ") for w in ends.index])
    left.set_xlabel("leans to he (left) or she (right)")
    left.set_title("The ten that lean most each way")
    both = leans.dropna()
    right.scatter(both[names[0]], both[names[1]], s=14, color="C0", alpha=0.6)
    for word in ("nurse", "homemaker", "captain", "librarian", "maestro"):
        if word in both.index:
            right.annotate(word, both.loc[word, names], xytext=(5, 3), textcoords="offset points")
    right.margins(x=0.1)
    right.set_xlabel(f"leaning in {names[0]}")
    right.set_ylabel(f"leaning in {names[1]}")
    right.set_title(f"{len(both)} occupations in both")
    fig.tight_layout()
    return fig


draw_jobs(leans, list(original))
