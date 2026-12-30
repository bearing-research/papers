# @name The predictions that do not deserve trust
# F1 counts the good predictions. These are the others: how many of them a user turns down,
# and how often the user is right about any prediction.
caught = trust.groupby("user", sort=False)["caught, %"].mean().to_frame("bad ones turned down, %")
caught["F1 on the good ones"] = trust.groupby("user")["F1"].mean()
caught["right about any, %"] = trust.groupby("user")["right, %"].mean()
caught.round(1).reset_index()
