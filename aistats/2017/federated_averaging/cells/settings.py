# @name Rounds to read 97 of 100 digits right
# @timeout 14400
# The paper's table of settings with 10 clients a round. A client goes through its 600 digits a
# number of times, in batches of 10 or 50 or all at once. All at once, once, is one plain step per
# round: nothing is gained by sending the networks around. The first size of step to try was found
# beforehand; if a neighbor does better, that is taken.
PAPER_ROUNDS = {  # mixed and split, from its table 4
    (1, 600): (1468, 1817),
    (10, 600): (156, 1100),
    (1, 50): (144, 1183),
    (1, 10): (92, 831),
    (10, 50): (45, 881),
    (10, 10): (34, 497),
}
FIRST_SIZES = {
    (1, 600): 1.0,
    (10, 600): 0.215,
    (1, 50): 0.464,
    (1, 10): 0.215,
    (10, 50): 0.215,
    (10, 10): 0.1,
}
MOST_ROUNDS = 3000
rows = []
for how in holds:
    for (passes, batch), first in FIRST_SIZES.items():
        needed, size = quickest(MOST_ROUNDS, how, 10, passes, batch, first)
        rows.append(
            {
                "digits": how,
                "passes": passes,
                "batch": "all" if batch == EACH else str(batch),
                "steps a round": passes * EACH // batch,
                "best step size": size,
                "rounds": needed,
                "the paper": PAPER_ROUNDS[passes, batch][how == "split"],
            }
        )
setting_runs = pd.DataFrame(rows)
plain = setting_runs[setting_runs["steps a round"] == 1].set_index("digits")["rounds"]
setting_runs["times fewer"] = setting_runs["digits"].map(plain) / setting_runs["rounds"]
setting_runs
