# @name Is gender one direction?
# @fetch questions_file https://raw.githubusercontent.com/tmikolov/word2vec/20c129af10659f7c50e86e3be406df663beff438/questions-words.txt
def read_questions(path):
    """Google's analogies, as (kind, a, b, c, d) for a is to b as c is to d."""
    kind, questions = None, []
    for line in path.read_text().lower().splitlines():
        if line.startswith(":"):
            kind = line[2:]
        else:
            questions.append((kind, *line.split()))
    return questions


google = read_questions(questions_file)
related = {}
for kind, a, b, c, d in google:
    related.setdefault(kind, set()).update([(a, b), (c, d)])


def one_direction(index, vectors, draws=200):
    """The share of the first direction: gender's ten pairs, other relations', and chance."""
    rng = np.random.default_rng(0)

    def apart(pairs):
        return np.array([vectors[index[a]] - vectors[index[b]] for a, b in pairs])

    rows = [("gender, the ten pairs", *shares(apart(PAIRS))[:2])]
    chance = [shares(rng.normal(size=(10, 300)))[:2] for _ in range(draws)]
    rows.append(("random directions", *np.mean(chance, axis=0)))
    for kind, pairs in related.items():
        known = sorted(p for p in pairs if p[0] in index and p[1] in index)
        if kind == "family" or len(known) < 20:
            continue  # family is gender again
        some = [rng.choice(len(known), 10, replace=False) for _ in range(draws)]
        some = [shares(apart([known[i] for i in s]))[:2] for s in some]
        rows.append((kind.split("-", 1)[-1].replace("-", " "), *np.mean(some, axis=0)))
    return rows


directions = pd.DataFrame(
    [(name, *row) for name, e in original.items() for row in one_direction(*e)],
    columns=["embedding", "ten pairs of", "first direction, %", "second, %"],
)
directions[["first direction, %", "second, %"]] *= 100
# Does a direction from nine pairs put the tenth the right way round?
tenth = {
    name: [
        gender_direction(index, vectors, [p for p in PAIRS if p != left_out])
        @ difference(index, vectors, *left_out)
        for left_out in PAIRS
    ]
    for name, (index, vectors) in original.items()
}
for name, along in tenth.items():
    print(f"{name}: nine pairs order the tenth {sum(a > 0 for a in along)} times in ten")
directions.pivot(index="ten pairs of", columns="embedding", values="first direction, %").round(1)
