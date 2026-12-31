# @name The paper's table, again
# @timeout 7200
from time import perf_counter

WAYS = {
    "5 false words": Way(),
    "15 false words": Way(many=15),
    "tree": Way(how="tree"),
    "noise contrast, 5": Way(how="noise contrast"),
}


def judged(way, seed=0, text=plain, asked=asked, **changed):
    way = way._replace(**changed)
    began = perf_counter()
    vectors = learn(way, text, seed)
    minutes = (perf_counter() - began) / 60
    return vectors, minutes, answers(vectors, asked)


def scored(right, minutes):
    return {
        "minutes": minutes,
        "grammar": 100 * right[grammar].mean(),
        "meaning": 100 * right[~grammar].mean(),
        "all": 100 * right.mean(),
    }


rows, vectors, rights = [], {}, {}
for name, way in WAYS.items():
    for start in range(2):
        for part in (0.0, Way().leave_out):
            learned, minutes, right = judged(way, start, leave_out=part)
            rows.append(
                {"way": name, "left out": part > 0, "start": start} | scored(right, minutes)
            )
            rights[name, part > 0, start] = right
            if start == 0 and part:
                vectors[name] = learned
ways = pd.DataFrame(rows)
ways.drop(columns="start").groupby(["left out", "way"], sort=False).mean().reset_index().round(1)
