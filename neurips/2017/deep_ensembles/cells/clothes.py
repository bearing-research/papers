# @name The same with clothes
# @timeout 7200
on_clothes = groups(*clothes, (new_clothes[0], new_digits[0]), seed=50)
clothes_groups = judged(on_clothes, new_clothes[1])
clothes_table = clothes_groups.groupby(["way", "networks"], sort=False).mean()
clothes_table.drop(columns="group").reset_index().round(4)
