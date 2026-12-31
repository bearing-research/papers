# @name Add two words
# Written before looking at any sum.
SUMS = """
france capital paris, germany capital berlin, italy capital rome, spain capital madrid,
russia capital moscow, japan capital tokyo, china capital beijing, greece capital athens,
egypt capital cairo, austria capital vienna, poland capital warsaw, vietnam capital hanoi,
japan currency yen, china currency yuan, india currency rupee, russia currency ruble,
mexico currency peso, poland currency zloty, korea currency won, thailand currency baht,
brazil language portuguese, mexico language spanish, austria language german,
israel language hebrew, iran language persian, egypt language arabic,
russia river volga, egypt river nile, germany river rhine, france river seine,
england river thames, china river yangtze, india river ganges, iraq river tigris,
germany airline lufthansa, australia airline qantas, france airline air_france,
france composer debussy, germany composer bach, austria composer mozart
"""


def nearest_five(vector, unit, but):
    close = unit @ vector
    close[list(but)] = -np.inf
    return set(np.argsort(-close)[:5])


def sums(vectors, text):
    """How often is the wanted word among the five nearest to the sum, and to each word alone?"""
    number = {word: n for n, word in enumerate(text.words)}
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    found = []
    for line in SUMS.replace("\n", " ").split(","):
        names = line.split()
        if all(name in number for name in names):
            one, other, wanted = (number[name] for name in names)
            asked_of = {"sum": unit[one] + unit[other], "first": unit[one], "second": unit[other]}
            hits = {k: wanted in nearest_five(v, unit, (one, other)) for k, v in asked_of.items()}
            near = nearest_five(asked_of["sum"], unit, (one, other))
            best = ", ".join(text.words[sorted(near, key=lambda n: -unit[n] @ asked_of["sum"])])
            found.append(
                {"words": " + ".join(names[:2]), "wanted": names[2]} | hits | {"near": best}
            )
    return pd.DataFrame(found)


added = sums(phrase_vectors["tree"], texts["with phrases"])
print(added[["sum", "first", "second"]].mean().mul(100).round(0).to_dict())
added
