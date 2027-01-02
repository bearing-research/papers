# @name How strong must the soft fix be?
STRENGTHS = (0.2, 10, 100, 1_000, 10_000)


def try_strengths(index, vectors, strengths=STRENGTHS):
    gender = gender_direction(index, vectors)
    before = direct_bias(index, vectors, gender)
    return [
        {
            "strength": s,
            "leaning left, %": 100 * direct_bias(index, v, gender) / before,
            "WS": likeness_score(index, v, LIKENESS_TESTS["WS"]),
            "Google, family": analogy_score(index, v, FAMILY),
        }
        for s in strengths
        for v in [soft_debias(index, vectors, s)]
    ]


strengths = pd.DataFrame(
    [{"embedding": name, **row} for name, e in original.items() for row in try_strengths(*e)]
)
strengths.round(1)
