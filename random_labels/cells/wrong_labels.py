# @name Exact, or not quite
# @timeout 3600
from scipy.linalg import eigh

FEW = 8000  # pictures to learn from, so that every strength can be tried
WIDTHS = {"digits": (3.0, 5.0), "photos": (5.0, 8.0)}
STRENGTHS = (0, 0.001, 0.01, 0.1, 1, 10, 100)


def by_strength(train, test, width):
    """% wrong on new pictures, for each strength of the regularization, right labels or not."""
    (x, y), (new, real) = train, test
    x, y = x[:FEW], y[:FEW]
    sizes, ways = eigh(alike(x, x, width).astype(float), overwrite_a=True)
    seen_new = alike(new, x, width).astype(float) @ ways
    rows = []
    for share in (0, 0.4):
        wanted = ways.T @ np.eye(10)[with_wrong(y, share, np.random.default_rng(3))]
        for strength in STRENGTHS:
            said = (seen_new @ (wanted / (sizes[:, None] + strength))).argmax(axis=1)
            rows.append((width, share, strength, 100 * np.mean(said != real)))
    return rows


strengths = pd.DataFrame(
    [
        (name, *row)
        for name, widths in WIDTHS.items()
        for width in widths
        for row in by_strength(*ready(name), width)
    ],
    columns=["pictures", "width", "wrong", "strength", "error"],
)
# Each line is at the width that does best with every label fitted exactly.
exactly = strengths[strengths["strength"] == 0]
chosen = exactly.loc[exactly.groupby(["pictures", "wrong"])["error"].idxmin()]
at_width = strengths.merge(chosen[["pictures", "wrong", "width"]])
regularized = pd.DataFrame(
    {
        "width": chosen.set_index(["pictures", "wrong"])["width"],
        "labels fitted exactly": chosen.set_index(["pictures", "wrong"])["error"],
        "best strength": at_width.groupby(["pictures", "wrong"])["error"].min(),
    }
)
regularized.round(2).reset_index().rename(columns={"wrong": "labels made random"})
