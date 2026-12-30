# @name The same on pictures of clothes
clothes_x, clothes_y = ink(pictures["clothes"]["test"][0]), pictures["clothes"]["test"][1]
clothes_runs = pd.DataFrame(
    side_by_side(
        tested,
        [
            # Another plain network's examples: the next one of the three.
            (
                kind,
                EPOCHS,
                network,
                clothes_networks[(trial + 1) % 3],
                clothes_x,
                clothes_y,
                CLOTHES_EPS,
            )
            for (kind, trial), network in zip(clothes_jobs, clothes_networks, strict=True)
        ],
    )
)
clothes = average(clothes_runs, "network")
clothes.drop(columns="rounds").round(2).reset_index()
