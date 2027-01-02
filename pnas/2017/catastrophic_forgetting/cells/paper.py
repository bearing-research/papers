# @name What the paper's figure shows
# Read from the paper's own drawing of its figure 3, which keeps every point as a number.
# Panel A: % right on tasks A, B and C at the end of each training, for three methods.
PAPER_THREE = pd.DataFrame(
    [
        ("plain", "A", 97.3, 92.6, 87.0),
        ("plain", "B", None, 97.5, 93.4),
        ("plain", "C", None, None, 97.3),
        ("equal springs", "A", 97.7, 95.8, 96.0),
        ("equal springs", "B", None, 92.1, None),  # after C it is below what the figure shows
        ("equal springs", "C", None, None, 89.7),
        ("EWC", "A", 97.5, 97.5, 97.4),
        ("EWC", "B", None, 96.6, 96.5),
        ("EWC", "C", None, None, 95.1),
    ],
    columns=["method", "task", "after A", "after B", "after C"],
)
# Panel B: % right, averaged over the tasks so far, after two to ten of them.
PAPER_TEN = pd.DataFrame(
    {
        "EWC": [98.3, 98.2, 98.1, 97.9, 97.8, 97.6, 97.5, 97.1, 96.9],
        "dropout": [97.1, 95.4, 93.5, 91.0, 89.6, 87.8, 82.3, 82.2, 78.3],
    },
    index=pd.RangeIndex(2, 11, name="tasks"),
)
PAPER_SINGLE = 98.4
# Panel C: how far two tasks lean on the same weights, layer by layer.
PAPER_OVERLAP = pd.DataFrame(
    {
        "8 x 8": [0.79, 0.78, 0.83, 0.86, 0.88, 0.90],
        "26 x 26": [0.30, 0.53, 0.71, 0.79, 0.86, 0.89],
    },
    index=pd.RangeIndex(1, 7, name="layer"),
)
PAPER_THREE
