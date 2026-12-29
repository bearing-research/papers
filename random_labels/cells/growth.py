# @name More and more wrong labels
def passes_to(share, net=SMALL, pictures="photos", most=99):
    """How many passes until this % of the training pictures is right."""
    wanted = (networks["network"] == net) & (networks["pictures"] == pictures)
    run = networks[wanted & (networks["wrong"] == share) & (networks["decay"] == 0)]
    done = run.loc[run["train"] >= most, "pass"]
    return done.iloc[0] if len(done) else float("nan")


one_layer = on_photos[(on_photos["network"] == SMALL) & (on_photos["decay"] == 0)].sort_values(
    "wrong"
)
growth = pd.DataFrame(
    {
        "wrong": one_layer["wrong"],
        "train": one_layer["train"],
        "test error": 100 - one_layer["test"],
        "passes": [passes_to(share) for share in one_layer["wrong"]],
    }
).set_index("wrong")
growth["times longer"] = growth["passes"] / growth["passes"][0]
growth.join(PAPER_FIGURE.add_prefix("paper, ")).round(2).reset_index().rename(
    columns={"wrong": "labels made random"}
)
