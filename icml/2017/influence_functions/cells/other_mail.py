# @name The same, held back more or less, and in another mailbox
# @timeout 3600
other = [
    row | {"mailbox": name}
    for name, box in (("the paper's", first_box), ("another", Mail(1)))
    for decay in DECAYS
    for n in range(3)
    for row in repair(box, decay, n, ways=("influence", "loss"))
]
other = pd.DataFrame(other)
other_table = other.pivot_table(
    index=["mailbox", "decay"], columns="way", values=["found, %", "right, %"], sort=False
)
other_table.columns = [f"{what} by {way}" for what, way in other_table.columns]
other_table.round(1).reset_index()
