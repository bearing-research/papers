# @name Does more text help?
# @timeout 3600
growth = pd.DataFrame(
    [
        {"words, millions": round((some >= 0).sum() / 1e6, 1), "way": name}
        | scored(judged(WAYS[name], text=plain._replace(row=some))[2], np.nan)
        for name in ("5 false words", "tree")
        for part in (8, 4, 2)
        for some in [plain.row[: len(plain.row) // part]]
    ]
    + [
        {"words, millions": round((plain.row >= 0).sum() / 1e6, 1), "way": name}
        | scored(rights[name, True, 0], np.nan)
        for name in ("5 false words", "tree")
    ]
)
growth.pivot(index="words, millions", columns="way", values="all").reset_index().round(1)
