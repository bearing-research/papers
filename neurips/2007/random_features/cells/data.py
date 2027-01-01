# @name Four kinds of data
# @fetch cpu_file https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/8d0ff9103525b7e3579b180230fddb3186258301/reg_num/cpu_act.csv
# @fetch house_file https://huggingface.co/datasets/inria-soda/tabular-benchmark/resolve/8d0ff9103525b7e3579b180230fddb3186258301/reg_num/house_16H.csv
# @fetch adult_file https://huggingface.co/datasets/scikit-learn/adult-census-income/resolve/fbeef6ec0e6fd88a5028b94683144000a6b380d5/adult.csv
# @fetch forest_file https://huggingface.co/datasets/mstz/covertype/resolve/72ae206f21f416f3e7981183537e9ab071aff006/covtype.data
import numpy as np
import pandas as pd


def split(x, y, yes_no_columns, seed=0):
    """Shuffle, and keep a tenth of the rows as new ones. Columns get the same spread, or the same
    range where most of them only say yes or no."""
    order = np.random.default_rng(seed).permutation(len(x))
    known, new = np.split(order, [round(0.9 * len(x))])
    low, wide = x[known].mean(axis=0), x[known].std(axis=0)
    if yes_no_columns:
        low, wide = x[known].min(axis=0), np.ptp(x[known], axis=0)
    x = (x - low) / np.where(wide > 0, wide, 1)
    return x[known], y[known], x[new], y[new]


cpu, house, adult = (pd.read_csv(file) for file in (cpu_file, house_file, adult_file))
# The file names 52 of its 55 columns, so pandas would take the first three for an index.
forest = pd.read_csv(forest_file, header=None, skiprows=1).to_numpy(float)
people = pd.get_dummies(adult.drop(columns="income"), dtype=float)
YES_OR_NO = ("incomes", "forests")
TABLES = {
    "computer use": (cpu.drop(columns="usr"), cpu["usr"]),
    "house prices": (house.drop(columns="price"), house["price"]),
    "incomes": (people, np.where(adult["income"] == ">50K", 1, -1)),
    "forests": (forest[:, :-1], np.where(forest[:, -1] == 2, 1, -1)),
}
DATA = {
    name: split(np.asarray(x, float), np.asarray(y, float), name in YES_OR_NO)
    for name, (x, y) in TABLES.items()
}
pd.DataFrame(
    [
        {"data": name, "learned from": len(x), "new": len(new_x), "columns": x.shape[1]}
        for name, (x, _, new_x, _) in DATA.items()
    ]
)
