# @name What people asked for
# @fetch asked_file https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/ce990fff5aee388db2706f07820c578ab68e0453/items_human_ins.json
# @timeout 1800
import json
import random

with open(asked_file) as file:
    asked = json.load(file)


def fee(product):
    """The prices the shop shows, one or two, and 100 dollars where there is none."""
    given = product.get("pricing")
    if not given:
        return [100.0]
    return [float(re.sub(r"[^\d.]", "", part)) for part in given.split("$")[1:]][:2]


def price(product):
    """What a product costs: with two prices, somewhere between them, always the same place."""
    given = fee(product)
    return given[0] if len(given) == 1 else random.Random(product["asin"]).uniform(*given)


goals, seen, count = [], set(), 0
for _, _, product in raw_products(whole_shop()):
    asin = product["asin"]
    if asin == "nan" or len(asin) > 10 or asin in seen:
        continue
    seen.add(asin)
    count += 1
    for n, person in enumerate(asked.get(asin, [])):
        if not person["instruction_attributes"]:
            continue
        above = [10.0 * k for k in range(1, 100) if 10.0 * k > price(product)][:4]
        most = max(random.Random(f"{asin} {n}").sample(above, 2)) if len(above) > 1 else 1e6
        limit = f", and price lower than {most:.2f} dollars" if len(above) > 1 else ""
        goals.append(
            {
                "place": count - 1,
                "asin": asin,
                "text": person["instruction"].strip(".") + limit,
                "attributes": person["instruction_attributes"],
                "options": person["instruction_options"],
                "most": most,
                "name": product["name"],
                "query": product["query"].lower().strip(),
                "category": product["product_category"],
            }
        )

# The authors' own shuffle, so these are their 500 test instructions.
random.seed(233)
random.shuffle(goals)
people, goals = len(goals), goals[:500]
print(f"{count:,} products, {people:,} instructions, of which {len(goals)} are for the test")
goals[0]["text"]
