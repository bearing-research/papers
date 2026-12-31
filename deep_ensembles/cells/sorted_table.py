# @name How good are they, and how sure?
def judged(answers, y):
    """One row for each group: how it does on the known kinds, and on a stranger."""
    rows = []
    for way, many, group, (known, stranger, *_) in answers:
        mixed = np.concatenate([known, stranger])
        right = np.concatenate([known.argmax(axis=1) == y, np.zeros(len(stranger), bool)])
        sure = mixed.max(axis=1) >= 0.9
        rows.append(
            {"way": way, "networks": many, "group": group}
            | measures(known, y)
            | {
                "unsure of known": unsure(known).mean(),
                "unsure of strangers": unsure(stranger).mean(),
                "right when sure": 100 * right[sure].mean(),
            }
        )
    return pd.DataFrame(rows)


digit_groups = judged(on_digits, new_digits[1])
digit_table = digit_groups.groupby(["way", "networks"], sort=False).mean().drop(columns="group")
digit_table.reset_index().round(4)
