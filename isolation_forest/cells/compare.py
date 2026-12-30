# @name All of them on the paper's tables
def compare(tables, methods):
    """The area under the curve of every method on every table: the average of ten forests, and
    the others once, since they have no luck in them."""
    jobs = [(x, odd, seed) for x, odd in tables.values() for seed in SEEDS]
    ours = np.reshape(side_by_side(forest_auc, jobs), (len(tables), len(SEEDS)))
    rows = []
    for (name, (x, odd)), forests in zip(tables.items(), ours, strict=True):
        row = {"table": name, "rows": len(x), "isolation forest": forests.mean()}
        row["give or take"] = forests.std(ddof=1)
        for title, (method, most_rows) in methods.items():
            row[title] = auc(method(x), odd) if len(x) <= most_rows else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("table")


compared = compare(
    tables,
    {
        "distance": (distance, np.inf),
        "LOF": (density, 100_000),
        "random forest": (random_forest, 1_000),
        "histograms": (histograms, np.inf),
    },
)
compared.round(3).reset_index()
