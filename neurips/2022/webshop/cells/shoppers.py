# @name Send the shoppers in
# @timeout 1800
from concurrent.futures import ThreadPoolExecutor


def rule(visit, query):
    """Take the first thing the search finds, and choose nothing."""
    visit.search(query)
    if visit.shown():
        visit.do(visit.read()[1][2])
        visit.press("buy now")


def named(text, wish):
    """How much of `text` the instruction names, and how many words that is."""
    have = set(words(text))
    return (len(have & wish) / len(have), len(have & wish)) if have else (0.0, 0)


def keywords(visit, query):
    """No learning: opens each of the first ten results, and buys the one within the price whose
    title and choices hold the most words of the instruction. In each group of choices it presses
    the one that the instruction names best."""
    visit.search(query)
    most = re.search(r"price lower than ([\d.]+)", query)
    most = float(most[1]) if most else np.inf
    wish = set(words(query.split(", and price lower than")[0]))
    best = (False, -1), None
    for action in [a for a in visit.read()[1] if a.startswith("click[item - ")]:
        visit.do(action)
        item = visit.item
        text = " ".join([item["title"], *(v for some in item["options"].values() for v in some)])
        cheap = float(item["tag"].split()[0][1:]) <= most
        best = max(best, ((cheap, named(text, wish)[1]), action), key=lambda one: one[0])
        visit.press("< prev")
    if best[1] is None:
        return
    visit.do(best[1])
    for values in visit.item["options"].values():
        value = max(values, key=lambda v: named(v, wish), default="")
        if named(value, wish)[1]:
            visit.press(value)
    visit.press("buy now")


def trained(visit, n, chooser, limit=100):
    """The authors' shopper types any of the searches it may type. From then on it reads each page,
    and presses a button drawn by its chance."""
    while visit.bought is None and visit.steps < limit:
        if visit.where == "door":
            visit.search(visit.chance.choice(visit.offered))
        else:
            page, actions = visit.read()
            visit.do(visit.chance.choices(actions, chooser(page, actions))[0])


NO_PURCHASE = dict.fromkeys(["score", "attributes", "options", "type", "price"], 0.0)


def outcome(visit, scorer):
    got = scorer(visit.bought, visit.picked.values(), visit.goal) if visit.bought else NO_PURCHASE
    if not visit.goal["options"]:
        got = {**got, "options": np.nan}
    trip = {"pages": visit.steps, "items": len(visit.opened), "searches": visit.searches}
    return got | {"right": got["score"] == 1} | trip


def send(shopper, shop="all", offered=None, hands=2):
    """One shopper, once for each instruction. `offered` has the searches it may choose from. Each
    of the `hands` works through its own share of the trips, with its own shelf and scorer."""

    def share(first):
        shelf, scorer, trips = Shelf(whole_shop(), qualities), Scorer(), {}
        for n in range(first, len(goals), hands):
            visit = Visit(goals[n], shelf, found[shop], n, offered[n] if offered else ())
            shopper(visit, n)
            trips[n] = outcome(visit, scorer)
        return trips

    with ThreadPoolExecutor(hands) as pool:
        trips = {n: trip for some in pool.map(share, range(hands)) for n, trip in some.items()}
    return pd.DataFrame([trips[n] for n in range(len(goals))])


def summary(trips):
    """Averages over the instructions: scores and successes in percent, then counts."""
    parts = ["score", "right", "attributes", "options", "type", "price"]
    return pd.concat([100 * trips[parts].mean(), trips[["pages", "items", "searches"]].mean()])


by_rule = {shop: send(lambda visit, n: rule(visit, instructions[n]), shop) for shop in SHOPS}
by_words = {shop: send(lambda visit, n: keywords(visit, instructions[n]), shop) for shop in SHOPS}
pd.DataFrame({"rule": summary(by_rule["all"]), "words": summary(by_words["all"])}).T.round(1)
