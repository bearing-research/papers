# @name The same on pictures of clothes
clothes = by_round.loc["clothes"]


def steps_to_match(tickets):
    """Another clock: steps until as many checked pictures are right as the whole network has at
    its best step. None if that never comes."""
    every = STEPS // len(tickets["check right"].iloc[0])
    wanted = {
        done["trial"]: done["check right"][done["best step"] // every - 1]
        for _, done in tickets[tickets["round"] == 0].iterrows()
    }
    rows = []
    for _, done in tickets.iterrows():
        there = np.array(done["check right"]) >= wanted[done["trial"]]
        steps = (there.argmax() + 1) * every if there.any() else None
        rows.append({"trial": done["trial"], "round": done["round"], "steps": steps})
    return pd.DataFrame(rows).pivot_table(index="round", columns="trial", values="steps")


by_clock = {
    name: steps_to_match(tickets[tickets["pictures"] == name]).mean(axis=1)
    for name in ("digits", "clothes")
}
clothes_table = clothes.assign(**{"steps to match the whole": by_clock["clothes"]})
clothes_table.round(2).reset_index(drop=True)
