# @name A column that the model never looks at
def twins(alike):
    """The model returns its first column and ignores the second, which goes along with it with a
    correlation of `alike`. Both columns of the row to explain are 1."""
    guess = np.array(
        [0.0, 1.0, alike, 1.0]
    )  # The first column's average: given none, 1st, 2nd, both.
    return exactly(lambda sets: guess, 2), exactly(lambda sets: sets[:, 0] * 1.0, 2)


pd.DataFrame(
    [
        {
            "correlation": alike,
            "used column, by the definition": given[0],
            "ignored column, by the definition": given[1],
            "used column, in practice": practice[0],
            "ignored column, in practice": practice[1],
        }
        for alike in (0.0, 0.5, 0.9, 1.0)
        for given, practice in [twins(alike)]
    ]
)
