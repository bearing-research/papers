# /// script
# requires-python = ">=3.12"
# ///
"""Write the catalog from each paper's paper.toml: the newest papers in the README, CATALOG.md,
a README.md for each conference or journal, and a page for each topic, year and word in catalog/.

uv run catalog.py            # after adding a paper or changing its paper.toml or results
uv run catalog.py --check    # fail if a page is out of date
"""

import re
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
MAIN_CLAIMS = re.compile(r"^\| main claim \| where \|.*\n\| ---.*\n((?:\|.*\n)+)", re.MULTILINE)
# A verdict on a main claim, as counted: of one, and of more.
KINDS = {
    "holds": ("holds", "hold"),
    "in part": ("holds in part", "hold in part"),
    "does not hold": ("does not hold", "do not hold"),
}
# How a paper held up, best first; SCORING.md says when each is given.
WORDS = ["Held up", "Mostly held up", "Mixed", "Did not hold up", "Too early to say"]
# On every page but the README and CATALOG.md, which tells them from pages written by hand.
BY = "Written by `catalog.py`."
# How many papers the README has; the rest are on the catalog's pages.
NEWEST = 10


def counts(tests: Counter[str]) -> str:
    return ", ".join(f"{tests[k]} {KINDS[k][tests[k] > 1]}" for k in KINDS if tests[k])


@dataclass(frozen=True)
class MainClaims:
    """What the tests of a paper's main claims gave, on its own setup and beyond it."""

    own: Counter[str]
    beyond: Counter[str]
    untested: int

    @property
    def word(self) -> str:
        tested = self.own.total()
        if not tested or tested < self.untested:
            return "Too early to say"
        if self.own["holds"] == tested:
            return "Held up"
        if self.own["does not hold"] > tested / 2:
            return "Did not hold up"
        if self.own["holds"] >= tested / 2 and not self.own["does not hold"]:
            return "Mostly held up"
        return "Mixed"

    @property
    def tested(self) -> str:
        said = f"{self.own.total()} of {self.own.total() + self.untested} main claims tested"
        return f"{said}: {counts(self.own)}" if self.own else said


def main_claims(rows: list[str]) -> MainClaims:
    """From a table of main claims, whose fourth and sixth columns are the verdicts."""
    own, beyond = (Counter(row.split("|")[column].strip() for row in rows) for column in (4, 6))
    if unknown := (own | beyond).keys() - KINDS.keys() - {"not tested"}:
        sys.exit(f"Not a verdict on a main claim: {', '.join(sorted(unknown))}")
    untested = own.pop("not tested", 0)
    beyond.pop("not tested", None)
    return MainClaims(own, beyond, untested)


@dataclass(frozen=True)
class Paper:
    folder: str
    rebuilt: datetime
    title: str
    authors: list[str]
    venue: str
    year: int
    link: str
    topics: list[str]
    finding: str
    download: str
    time: str
    main: MainClaims

    @property
    def byline(self) -> str:
        if len(self.authors) > 5:
            return f"{self.authors[0]} and {len(self.authors) - 1} others"
        return " and ".join(filter(None, [", ".join(self.authors[:-1]), self.authors[-1]]))


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def read(folder: Path) -> Paper:
    about = tomllib.loads((folder / "paper.toml").read_text(encoding="utf-8"))
    notebook = tomllib.loads((folder / "notebook.toml").read_text(encoding="utf-8"))
    path = folder.relative_to(ROOT).as_posix()
    if path != (right := f"{slug(about['venue'])}/{about['year']}/{folder.name}"):
        sys.exit(f"{path} belongs in {right}, as its paper.toml says")
    results = (folder / "RESULTS.md").read_text(encoding="utf-8")
    main = MAIN_CLAIMS.search(results)
    if main is None:
        sys.exit(f"{path}/RESULTS.md has no table that starts: | main claim | where |")
    claims = main_claims(main[1].splitlines())
    return Paper(folder=path, rebuilt=notebook["created_at"], main=claims, **about)


def count(papers: list[Paper]) -> str:
    return f"{len(papers):,} paper{'s' if len(papers) > 1 else ''}"


def held_up(p: Paper) -> str:
    beyond = f" Beyond the paper's setup: {counts(p.main.beyond)}." if p.main.beyond else ""
    return f"**[{p.main.word}](SCORING.md).** {p.main.tested}.{beyond}"


def table(papers: list[Paper]) -> str:
    rows = [
        f"| [{p.title}]({p.folder}/) <br> {p.byline}, {p.venue} {p.year} "
        f"| {p.finding} <br> {held_up(p)} [Results]({p.folder}/RESULTS.md) "
        f"| {p.download}, {p.time} |"
        for p in papers
    ]
    head = "| Paper | What came out | First download, and time on four cores |\n|---|---|---|\n"
    return head + "\n".join(rows)


def line(p: Paper, up: str) -> str:
    return f"- [{p.title}]({up}{p.folder}/), {p.byline}, {p.venue} {p.year}. {p.main.word}."


def shelf(name: str, papers: list[Paper], up: str) -> str:
    """A page of one conference, topic, year or word: its papers by year, newest first."""
    lines = [
        f"# {name}",
        "",
        f"{count(papers)}, rebuilt. {BY} [The whole catalog]({up}CATALOG.md)",
    ]
    for year in sorted({p.year for p in papers}, reverse=True):
        lines += ["", f"## {year}", ""]
        lines += [line(p, up) for p in papers if p.year == year]
    return "\n".join(lines) + "\n"


def catalog(papers: list[Paper]) -> dict[str, str]:
    """Every page but the README, by its path."""
    words = [w for w in WORDS if any(p.main.word == w for p in papers)]
    years = sorted({p.year for p in papers}, reverse=True)
    facets = {
        "conference or journal": {
            v: (f"{slug(v)}/README.md", [p for p in papers if p.venue == v])
            for v in sorted({p.venue for p in papers})
        },
        "topic": {
            t: (f"catalog/topic/{slug(t)}.md", [p for p in papers if t in p.topics])
            for t in sorted({t for p in papers for t in p.topics})
        },
        "year": {
            str(y): (f"catalog/year/{y}.md", [p for p in papers if p.year == y]) for y in years
        },
        "how they held up": {
            w: (f"catalog/held_up/{slug(w)}.md", [p for p in papers if p.main.word == w])
            for w in words
        },
    }
    pages: dict[str, str] = {}
    index = ["# Catalog", "", f"{count(papers)}, rebuilt. Written by `catalog.py`;"]
    index += ["change a paper's `paper.toml` or its notebook instead."]
    for facet, shelves in facets.items():
        index += ["", f"## By {facet}", ""]
        if facet == "how they held up":
            index += ["[SCORING.md](SCORING.md) says what each word means.", ""]
        for name, (path, members) in shelves.items():
            if path in pages:
                sys.exit(f"{path} is the page of two names: {name} is one of them")
            pages[path] = shelf(name, members, "../" * path.count("/"))
            link = path.removesuffix("README.md")
            index.append(f"- [{name}]({link}), {count(members)}")
    return pages | {"CATALOG.md": "\n".join(index) + "\n"}


def main() -> None:
    # At any depth, so that read() refuses one in the wrong place.
    notebooks = (path.relative_to(ROOT) for path in ROOT.rglob("notebook.toml"))
    papers = [
        read(ROOT / path.parent)
        for path in notebooks
        if not any(part.startswith(".") for part in path.parts)
    ]
    papers.sort(key=lambda p: (-p.year, p.title))

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start, end = "<!-- papers: written by catalog.py -->\n\n", "\n\n<!-- end of papers -->"
    before, rest = readme.split(start)
    after = rest.split(end)[1]
    newest = sorted(papers, key=lambda p: p.rebuilt, reverse=True)[:NEWEST]
    pages = catalog(papers) | {"README.md": before + start + table(newest) + end + after}

    # The pages of a topic or a conference that no paper has any more.
    gone = {
        path.relative_to(ROOT).as_posix()
        for path in [*ROOT.glob("catalog/*/*.md"), *ROOT.glob("*/README.md")]
        if BY in path.read_text(encoding="utf-8")
    } - pages.keys()
    stale = [
        path
        for path, text in pages.items()
        if not (ROOT / path).exists() or (ROOT / path).read_text(encoding="utf-8") != text
    ]
    if sys.argv[1:] == ["--check"]:
        if stale or gone:
            sys.exit(f"Out of date: {', '.join([*stale, *gone])}. Run: uv run catalog.py")
        return
    for path in gone:
        (ROOT / path).unlink()
    for path in stale:
        (ROOT / path).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / path).write_text(pages[path], encoding="utf-8")


if __name__ == "__main__":
    main()
