# @name The same for other groups
def small_groups():
    """Every kind of patient that is about as rare as children, 100 to 1,000 of the 101,766."""
    for name in told.columns.drop(NUMBERS):
        members = told[name].to_numpy() == 1
        back = back_soon[members].sum()
        if 100 <= members.sum() <= 1000 and back >= 3 and name != "age: [0-10)":
            yield name, members


found = []
for name, members in small_groups():
    row = {"patients with": name, "in all": int(members.sum())} | mismatch(members)
    row.pop("weights", None)
    found.append(row)
found = pd.DataFrame(found)
# The ten where the four stand out the least.
found.nsmallest(10, "times the next").round(1)
