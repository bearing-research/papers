# @name Eight tables with a number to foretell
# @fetch concrete_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/concrete/data/data.txt
# @fetch energy_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/energy/data/data.txt
# @fetch arm_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/kin8nm/data/data.txt
# @fetch ship_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/naval-propulsion-plant/data/data.txt
# @fetch power_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/power-plant/data/data.txt
# @fetch protein_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/protein-tertiary-structure/data/data.txt
# @fetch wine_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/wine-quality-red/data/data.txt
# @fetch yacht_file https://raw.githubusercontent.com/yaringal/DropoutUncertaintyExps/master/UCI_Datasets/yacht/data/data.txt
import numpy as np
import pandas as pd


def table(file, answer=-1, columns=None):
    """Its columns, without those that never change, and the number to foretell."""
    rows = np.loadtxt(file)
    answers = rows[:, answer]
    x = np.delete(rows, answer, axis=1)[:, :columns]
    return x[:, x.std(axis=0) > 0], answers


# The ship has a second answer in its last column, which is left out.
TABLES = {
    "concrete": table(concrete_file),
    "energy": table(energy_file),
    "robot arm": table(arm_file),
    "ship": table(ship_file, 16, 16),
    "power plant": table(power_file),
    "protein": table(protein_file),
    "red wine": table(wine_file),
    "yacht": table(yacht_file),
}
pd.DataFrame([{"table": n, "rows": len(x), "columns": x.shape[1]} for n, (x, _) in TABLES.items()])
