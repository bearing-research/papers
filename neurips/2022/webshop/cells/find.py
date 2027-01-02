# @name Search for everything that will be typed
# @fetch qualities_file https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/ce990fff5aee388db2706f07820c578ab68e0453/items_ins_v2.json
# @timeout 3600
SHOPS = {"1,000": 1_000, "10,000": 10_000, "100,000": 100_000, "all": None}
instructions = [goal["text"].lower() for goal in goals]
typed = sorted(set(instructions) | {ask for some in five for ask in some})

search = Search(whole_shop(), typed)
wanted = np.isin(search.asins, [goal["asin"] for goal in goals])
found = {}
for shop, first in SHOPS.items():
    # The same instructions in a smaller shop: what they are after stays, other products go.
    inside = None if first is None else wanted | (np.arange(len(wanted)) < first)
    find = search.shop(inside)
    found[shop] = {query: find(query) for query in typed}

# The qualities the authors gave the products that some search finds. The score looks at them.
seen_places = {int(start) for shop in found.values() for some in shop.values() for start, _ in some}
numbers = np.searchsorted(search.where[:, 0], sorted(seen_places))
given = orjson.loads(qualities_file.read_bytes())
qualities = {
    asin: given.get(asin, {}).get("attributes") for asin in (search.asins[n] for n in numbers)
}
print(f"{len(qualities):,} products are found by some search")
pd.Series({shop: np.mean([len(f) for f in some.values()]) for shop, some in found.items()})
