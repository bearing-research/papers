# @name Every label of 60,000 digits and 50,000 photos
# @timeout 7200
# The paper does not give its widths. These came out of trials on 8,000 and 20,000 pictures.
WIDTH = {"digits": 5.0, "photos": 5.0}


def ready(pictures):
    """The pictures as they are, each number from 0 to 1."""
    parts = {"digits": digits, "photos": photos}[pictures].values()
    return [(x.astype("f4") / np.float32(255), y) for x, y in parts]


exact = pd.DataFrame(
    [(name, *exact_fit(*ready(name), width)) for name, width in WIDTH.items()],
    columns=["pictures", "wrong in training, %", "wrong on new ones, %"],
)
exact.assign(**{"the paper, %": exact["pictures"].map(PAPER_KERNEL)}).round(2)
