# @name Table 1: right and random labels
on_photos = ends.xs("photos", level="pictures").reset_index()
table_1 = (
    on_photos[on_photos["wrong"].isin([0, 1])]
    .assign(**{"weight decay": lambda t: np.where(t["decay"] > 0, "yes", "no")})
    .set_index(["network", "wrong", "weight decay"])[["train", "test"]]
    .join(PAPER_TABLE.add_prefix("paper, "))
)
shown = table_1.reset_index()
shown.insert(1, "labels", np.where(shown["wrong"] == 1, "random", "right"))
shown.drop(columns="wrong").round(2)
