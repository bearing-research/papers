# @name The same methods on tables the paper did not use
more_compared = compare(
    more_tables,
    {
        "distance": (distance, np.inf),
        "LOF": (density, np.inf),
        "histograms": (histograms, np.inf),
    },
)
RIVALS = ["distance", "LOF", "histograms"]


def ahead(table):
    """On how many tables the forest is ahead of each rival, and by how much on average."""
    away = pd.DataFrame({name: table["isolation forest"] - table[name] for name in RIVALS})
    return pd.DataFrame(
        {
            "the forest against": RIVALS,
            "better on": (away > 0).sum().to_numpy(),
            "of": away.notna().sum().to_numpy(),
            "average difference": away.mean().to_numpy(),
        }
    ).set_index("the forest against")


more_ahead = ahead(more_compared)
more_ahead.round(3).reset_index()
