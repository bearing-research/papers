# @name More clients a round, or fewer
# @timeout 14400
# One pass over a client's digits, as in the paper's table for this network, with the digits all at
# once or in batches of 10. Each step size is the one that was best with 10 clients, or a neighbor.
best_sizes = {
    (run["digits"], run["passes"], run["batch"]): run["best step size"]
    for run in setting_runs.to_dict("records")
}
rows = []
for how, batch, most in (("mixed", EACH, 3000), ("mixed", 10, 1000), ("split", 10, 5000)):
    at_10 = best_sizes[how, 1, "all" if batch == EACH else str(batch)]
    for taking in (1, 10, 50):
        needed, size = quickest(most, how, taking, 1, batch, at_10)
        rows.append(
            {
                "digits": how,
                "batch": "all" if batch == EACH else str(batch),
                "clients a round": taking,
                "best step size": size,
                "rounds": needed,
            }
        )
client_runs = pd.DataFrame(rows)
client_runs.pivot(
    index=["digits", "batch"], columns="clients a round", values="rounds"
).reset_index()
