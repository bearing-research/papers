# @name The shop's pages, as text
from functools import lru_cache


class Shelf:
    """Products by their place in the file."""

    def __init__(self, path, qualities):
        self.file, self.qualities = open(path, "rb"), qualities
        self.at = lru_cache(20_000)(self.read)

    def read(self, start, end):
        self.file.seek(start)
        raw = orjson.loads(self.file.read(end - start))
        prices = fee(raw)
        return {
            "asin": raw["asin"],
            "title": raw["name"],
            "about": raw["full_description"],
            "bullets": bullets_of(raw),
            "options": options_of(raw),
            "tag": " to ".join(f"${p}" for p in prices),
            "price": price(raw),
            "query": raw["query"].lower().strip(),
            "category": raw["product_category"],
            "attributes": self.qualities[raw["asin"]] or [],
        }


def button(text, pressed=False):
    return f"[clicked button] {text} [clicked button_]" if pressed else f"[button] {text} [button_]"


class Visit:
    """One trip to the shop, from the instruction to the purchase."""

    def __init__(self, goal, shelf, found, seed, offered=()):
        self.goal, self.shelf, self.found, self.offered = goal, shelf, found, offered
        self.chance = random.Random(seed)
        self.steps = self.searches = 0
        self.opened = set()
        self.bought = None
        self.enter()

    def enter(self):
        self.where, self.seen, self.item, self.picked = "door", set(), None, {}

    def search(self, query):
        self.steps, self.searches = self.steps + 1, self.searches + 1
        self.query, self.page = query, 1
        self.where = "results"

    def shown(self):
        places = self.found[self.query][10 * (self.page - 1) : 10 * self.page]
        return [self.shelf.at(*map(int, place)) for place in places]

    def read(self):
        """The page, and what can be done there."""
        lines = ["Instruction:", self.goal["text"], button("Back to Search")]
        buttons = ["back to search"]
        if self.where == "results":
            lines += [f"Page {self.page} (Total results: {len(self.found[self.query])})"]
            if self.page > 1:
                lines, buttons = [*lines, button("< Prev")], [*buttons, "< prev"]
            lines, buttons = [*lines, button("Next >")], [*buttons, "next >"]
            for item in self.shown():
                lines += [button(item["asin"], item["asin"] in self.seen)]
                lines += [item["title"], item["tag"]]
                buttons += [f"item - {item['title'].lower()}"]
        else:
            lines, buttons = [*lines, button("< Prev")], [*buttons, "< prev"]
        if self.where == "item":
            pressed = []
            for name, values in self.item["options"].items():
                lines += [name]
                for value in values:
                    clicked = value in self.picked.values()
                    lines += [button(value, clicked)]
                    pressed += [value] * clicked
            lines += [self.item["title"], f"Price: {self.item['tag']}", "Rating: N.A."]
            lines += [button(b) for b in ("Description", "Features", "Reviews", "Buy Now")]
            buttons += ["description", "features", "reviews", "buy now"]
            buttons += [v for values in self.item["options"].values() for v in values]
            lines = [f"You have clicked {value}." for value in reversed(pressed)] + lines
        elif self.where == "description":
            lines += [self.item["about"]]
        elif self.where == "features":
            lines += self.item["bullets"]
        actions = [f"click[{name}]" for name in dict.fromkeys(buttons)]
        return "\n".join(line for line in lines if line.strip()), self.few(actions)

    def few(self, actions):
        """The authors' cut for long pages: each time a 21st button comes, ten of the later ones
        stay, drawn at random."""
        kept = []
        for action in actions:
            kept.append(action)
            if len(kept) > 20:
                kept = kept[:6] + self.chance.sample(kept[6:], 10)
        return kept

    def do(self, action):
        self.press(action.removeprefix("click[")[:-1])

    def press(self, name):
        self.steps += 1
        if name == "back to search":
            self.enter()
        elif name == "next >":
            self.page += 1
        elif name == "< prev" and self.where == "results":
            self.page -= 1
        elif name == "< prev" and self.where == "item":
            self.where, self.item, self.picked = "results", None, {}
        elif name == "< prev":
            self.where = "item"
        elif self.where == "results":
            self.item = next(i for i in self.shown() if f"item - {i['title'].lower()}" == name)
            self.where, self.picked = "item", {}
            self.seen.add(self.item["asin"])
            self.opened.add(self.item["asin"])
        elif name == "buy now":
            self.bought = self.item
        elif name in ("description", "features", "reviews"):
            self.where = name
        else:
            group = [key for key, values in self.item["options"].items() if name in values][-1]
            self.picked = {**self.picked, group: name}


visit = Visit(goals[0], Shelf(whole_shop(), qualities), found["all"], 0)
visit.search(five[0][0])
print(visit.read()[0][:1200])
