# @name A crowd of anomalies
PAPER = {"128 rows a tree": 0.91, "all rows": 0.67}
WIDTHS = [0.1, 0.3, 1.0]
DISTANCES = np.arange(1.0, 6.01, 0.25)


def two_crowds(seed, distance_away, width, rows=4096):
    """After Mulcross: a cloud of ordinary rows in four columns, and a tenth of the rows in two
    crowds, one on each side of it."""
    draw = np.random.default_rng(seed)
    odd = np.arange(rows) < rows // 10
    table = draw.normal(size=(rows, 4))
    side = np.where(np.arange(rows) % 2, 1, -1)[:, None] / 2
    table[odd] = (table * width + side * distance_away)[odd]
    return table, odd


def crowd_auc(width, distance_away, rows, seed):
    table, odd = two_crowds(seed, distance_away, width)
    return auc(library(table, seed, rows=rows), odd)


jobs = [(w, d, r, s) for w in WIDTHS for d in DISTANCES for r in (128, 4096) for s in SEEDS]
crowds = pd.DataFrame(jobs, columns=["width of a crowd", "distance", "rows a tree", "seed"])
crowds["AUC"] = side_by_side(crowd_auc, jobs)
crowds = crowds.groupby(["width of a crowd", "distance", "rows a tree"])["AUC"].mean().unstack()
crowds.columns = list(PAPER)

# The distance at which 128 rows a tree do as well as in the paper, for each width.
off = (crowds["128 rows a tree"] - PAPER["128 rows a tree"]).abs()
crowded = crowds.loc[off.groupby("width of a crowd").idxmin()]
crowded.round(3).reset_index()
