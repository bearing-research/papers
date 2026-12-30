# @name More and more wrong labels
FITTED = 98  # % right in training; a little below where the runs stop, so that all pass it


def passes_to(share, net=SMALL, pictures="photos"):
    """How many passes until the network has fitted its training pictures."""
    wanted = (networks["network"] == net) & (networks["pictures"] == pictures)
    run = networks[wanted & (networks["wrong"] == share) & (networks["decay"] == 0)]
    done = run.loc[run["train"] >= FITTED, "pass"]
    if done.empty:
        raise ValueError(f"{net} never fitted {pictures} with {share:.0%} of the labels random")
    return done.iloc[0]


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
