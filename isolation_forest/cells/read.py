# @name Read the paper's tables
# @fetch http https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/16_http.npz
# @fetch cover https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/10_cover.npz
# @fetch smtp https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/34_smtp.npz
# @fetch shuttle https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/32_shuttle.npz
# @fetch mammography https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/23_mammography.npz
# @fetch annthyroid https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/2_annthyroid.npz
# @fetch satellite https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/30_satellite.npz
# @fetch pima https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/29_Pima.npz
# @fetch breastw https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/4_breastw.npz
# @fetch ionosphere https://raw.githubusercontent.com/Minqi824/ADBench/3dac8221081e190f157d78e93bfa8867f90d0965/adbench/datasets/Classical/18_Ionosphere.npz
import numpy as np
import pandas as pd


def read(path):
    """The columns of a table, and which rows are anomalies."""
    with np.load(path) as kept:
        return kept["X"].astype("f8"), kept["y"] == 1


tables = {
    "Http": read(http),
    "ForestCover": read(cover),
    "Smtp": read(smtp),
    "Shuttle": read(shuttle),
    "Mammography": read(mammography),
    "Annthyroid": read(annthyroid),
    "Satellite": read(satellite),
    "Pima": read(pima),
    "Breastw": read(breastw),
    "Ionosphere": read(ionosphere),
}


def described(tables):
    return pd.DataFrame(
        [
            {"table": name, "rows": len(x), "columns": x.shape[1], "anomalies, %": 100 * odd.mean()}
            for name, (x, odd) in tables.items()
        ]
    )


described(tables).round(2)
