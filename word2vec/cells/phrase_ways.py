# @name The paper's table of phrases, again
# @timeout 7200
rows, phrase_vectors, phrased = [], {}, texts["with phrases"]
for name in ("5 false words", "15 false words", "tree"):
    for part in (0.0, Way().leave_out):
        learned, _, right = judged(WAYS[name], 0, phrased, asked_too, leave_out=part)
        rows.append({"way": name, "left out": part > 0, "right": 100 * right.mean()})
        if part:
            phrase_vectors[name] = learned
phrase_ways = pd.DataFrame(rows).pivot(index="way", columns="left out", values="right")
phrase_ways = phrase_ways.loc[list(dict.fromkeys(row["way"] for row in rows))]
phrase_ways.columns = ["with all words", "frequent ones left out"]
phrase_ways.reset_index().round(1)
