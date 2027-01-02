# @name The authors' score for a purchase
# @fetch english https://huggingface.co/spacy/en_core_web_sm/resolve/8fb6f8155286360bf5486fe399e2738d1df7ded2/en_core_web_sm-any-py3-none-any.whl
# @timeout 1800
from io import BytesIO
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import spacy
from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

ENGLISH = english.read_bytes()
COLORS = """alabaster apricot aqua ash asphalt azure banana beige black blue blush bordeaux bronze
brown burgundy camel camo caramel champagne charcoal cheetah chestnut chocolate christmas coffee
cognac copper coral cranberry cream crystal dark denim eggplant elephant espresso fuchsia gold
granite grape graphite grass gray green grey heather indigo ivory ivy khaki lavender lemon leopard
light lilac lime magenta maroon mauve merlot midnight mint mocha multicolor mushroom mustard natural
navy nude olive orange peach pewter pink plum purple rainbow red rose royal rust sand sapphire
seashell silver skull slate steel stone stonewash sunflower tan taupe teal tiger turquoise violet
walnut wheat white wine yellow""".split()


def plain(option):
    """The first color a choice names, or the choice itself."""
    return next((color for color in COLORS if color in option), option)


def alike(one, other):
    """Do they share most of their words? Anything but letters and numbers is ignored."""
    return round(fuzz.token_set_ratio(one, other, processor=default_process)) > 85


class Scorer:
    def __init__(self):
        with TemporaryDirectory() as folder:
            ZipFile(BytesIO(ENGLISH)).extractall(folder)
            model = next(Path(folder).glob("*/*/config.cfg")).parent
            self.reader = spacy.load(model, exclude=["parser", "ner", "lemmatizer"])
        self.nouns = lru_cache(100_000)(self.find_nouns)

    def find_nouns(self, name):
        return {t.text.lower() for t in self.reader(name) if t.pos_ in ("NOUN", "PROPN")}

    def type(self, item, goal):
        """Is it the kind of thing that was asked for?"""
        wanted = self.nouns(goal["name"])
        shared = len(self.nouns(item["title"]) & wanted) / len(wanted) if wanted else 0.2
        parts = ({p.strip() for p in x["category"].split("›")} for x in (item, goal))
        same = item["query"] == goal["query"] or len(set.intersection(*parts)) >= 2
        if shared < 0.1:
            return 0.1 if shared else 0.0
        return 1.0 if same or shared > 0.2 else 0.5

    def attributes(self, item, goal):
        """How many of the wanted qualities does it have?"""
        text = [item["title"], " ".join(item["bullets"]), item["about"]]
        text = "\n".join(text).lower()
        return sum(
            any(alike(have, want) for have in item["attributes"]) or want in text
            for want in goal["attributes"]
        )

    def options(self, picked, goal):
        """How many of the wanted choices were made?"""
        picked = [plain(p) for p in picked]
        return sum(any(alike(p, plain(want)) for p in picked) for want in goal["options"])

    def __call__(self, item, picked, goal):
        """All of it, and its four parts."""
        kind, has = self.type(item, goal), self.attributes(item, goal)
        chose, cheap = self.options(picked, goal), item["price"] <= goal["most"]
        wanted, choices = len(goal["attributes"]), len(goal["options"])
        return {
            "score": kind * (has + chose + cheap) / (wanted + choices + 1),
            "attributes": has / wanted,
            "options": chose / choices if choices else np.nan,
            "type": kind,
            "price": float(cheap),
        }
