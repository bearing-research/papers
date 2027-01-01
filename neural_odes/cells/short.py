# @name Is the solver still needed?
# @timeout 3600
short = pd.DataFrame(
    [
        {
            "start": seed,
            "even steps": n,
            "looks": 4 * n,
            "wrong, %": percent_wrong(readers["flow", seed][0], ("even steps", n)),
        }
        for seed in range(3)
        for n in (1, 2, 4, 8)
    ]
)
short.groupby(["even steps", "looks"])["wrong, %"].mean().round(2).reset_index()
