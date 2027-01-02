# @name Where it ends, and a push for the plain way
# @timeout 14400
# First: many more rounds than the target takes, from two starts, for one plain step a round and for
# averaging at its best setting. Second: one plain step a round, but the server keeps going a little
# in the direction of the rounds before, with the usual 0.9. Others showed that this helps when
# clients differ; does averaging still need far fewer rounds?
LONG = {(1, EACH): 4000, (10, 10): 400}
ends = {}
for (passes, batch), limit in LONG.items():
    size = best_sizes["mixed", passes, "all" if batch == EACH else str(batch)]
    for start in range(2):
        ends[passes, start] = curve(limit, "mixed", 10, passes, batch, size, seed=start)
end_table = pd.DataFrame(
    [
        {
            "passes": passes,
            "start": start,
            "rounds": len(shares),
            "best share read right": shares.max(),
        }
        for (passes, start), shares in ends.items()
    ]
)
pushed = {
    how: quickest(MOST_ROUNDS, how, 10, 1, EACH, 0.1 if how == "mixed" else 0.046, push=0.9)
    for how in holds
}
print(
    {
        how: f"with a push {needed:.0f} rounds, steps of {size}"
        for how, (needed, size) in pushed.items()
    }
)
end_table
