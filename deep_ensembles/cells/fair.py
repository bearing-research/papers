# @name One large network, and one that is told to be less sure
# @timeout 7200
from scipy.optimize import minimize_scalar

LARGE = (784, 600, 600, 600, 10)  # as many weights as five of the others


def cooled(chance, heat):
    """The same answer, less sure for a heat above one."""
    said = np.exp(np.log(np.clip(chance, 1e-30, 1)) / heat)
    return said / said.sum(axis=1, keepdims=True)


def heated(chance, y):
    """Find the heat on one half of the new pictures, and judge the other half with it. Then the
    other way round."""
    out = np.empty_like(chance)
    halves = np.arange(len(y)) % 2 == 0
    for fit in (halves, ~halves):
        best = minimize_scalar(
            lambda heat, fit=fit: measures(cooled(chance[fit], heat), y[fit])["surprise"],
            bounds=(0.2, 10),
            method="bounded",
        )
        out[~fit] = cooled(chance[~fit], best.x)
    return out


def compare(answers, x, y, new_x, new_y, seed):
    large = teach(x, y, jax.random.key(seed), nets=3, sizes=LARGE)
    ways = {
        "one network": [some[0] for way, many, _, some in answers if (way, many) == ("plain", 1)],
        "one large network": list(np.asarray(chances(large, new_x))),
        "five networks": [some[0] for way, many, _, some in answers if (way, many) == ("plain", 5)],
    }
    rows = []
    for way, group in ways.items():
        for heat in (False, True):
            each = [measures(heated(one, new_y) if heat else one, new_y) for one in group]
            rows.append({"way": way, "heat fitted": heat} | pd.DataFrame(each).mean().to_dict())
    return rows


fair = pd.concat(
    {
        "digits": pd.DataFrame(compare(on_digits, *digits, *new_digits, 70)),
        "clothes": pd.DataFrame(compare(on_clothes, *clothes, *new_clothes, 80)),
    },
    names=["pictures"],
).reset_index(level=0)
fair.round(4)
