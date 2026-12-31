# @name Is it better for rare words?
# A question is as rare as its rarest word.
rarest = plain.counts[asked].min(axis=1)
halves = {"rarer half": rarest <= np.median(rarest), "other half": rarest > np.median(rarest)}
rare = pd.DataFrame(
    [
        {"way": name, "questions": half, "left out": part, "start": start}
        | {"right": 100 * right[some].mean()}
        for (name, part, start), right in rights.items()
        for half, some in halves.items()
    ]
)
shown = rare.pivot_table(index=["way", "questions"], columns="left out", values="right", sort=False)
shown.columns = ["with all words", "frequent ones left out"]
shown.reset_index().round(1)
