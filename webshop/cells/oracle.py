# @name A shopper who never picks wrong
# @timeout 1800
def best_purchase(item, goal, scorer):
    """The score of an item with the best choices one could make on its page."""
    reached = {frozenset()}
    for values in item["options"].values():
        meets = {
            frozenset(n for n, want in enumerate(goal["options"]) if alike(value, plain(want)))
            for value in map(plain, values)
        }
        reached |= {one | other for one in reached for other in meets}
    met = max(map(len, reached))
    kind = scorer.type(item, goal)
    parts = scorer.attributes(item, goal) + met + (item["price"] <= goal["most"]) if kind else 0
    return kind * parts / (len(goal["attributes"]) + len(goal["options"]) + 1)


def perfect(queries, shop):
    """What a perfect shopper gets from the 50 products each search finds."""
    shelf, scorer = Shelf(whole_shop(), qualities), Scorer()
    best = [
        max((best_purchase(shelf.at(*map(int, p)), goal, scorer) for p in shop[query]), default=0.0)
        for goal, query in zip(goals, queries, strict=True)
    ]
    return {"score": 100 * np.mean(best), "right": 100 * np.mean(np.array(best) == 1)}


oracle = pd.DataFrame(
    {
        "the instruction": perfect(instructions, found["all"]),
        "the trained asker's best": perfect([some[0] for some in five], found["all"]),
    }
).T
oracle.round(1)
