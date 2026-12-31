# @name The same instructions, fewer products
sizes = pd.DataFrame(
    {
        "simple rule": {shop: 100 * trips["right"].mean() for shop, trips in by_rule.items()},
        "trained": {"1,000": 100 * small["right"].mean(), "all": 100 * taught["right"].mean()},
        "few lines of code": {shop: 100 * t["right"].mean() for shop, t in by_words.items()},
    }
).loc[list(SHOPS)]
sizes.rename_axis("products").reset_index().round(1)
