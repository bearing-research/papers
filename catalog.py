# /// script
# requires-python = ">=3.12"
# ///
"""Write the catalog from each paper's paper.toml: the README's table and CATALOG.md.

uv run catalog.py            # after adding a paper or changing its paper.toml or results
uv run catalog.py --check    # fail if either is out of date
"""

import re
import sys
import tomllib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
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


def read(folder: Path) -> Paper:
    about = tomllib.loads((folder / "paper.toml").read_text(encoding="utf-8"))
    results = (folder / "RESULTS.md").read_text(encoding="utf-8")
    main = MAIN_CLAIMS.search(results)
    if main is None:
        sys.exit(f"{folder.name}/RESULTS.md has no table that starts: | main claim | where |")
    claims = main_claims(main[1].splitlines())
    return Paper(folder=folder.name, main=claims, **about)


def grouped(papers: list[Paper], keys: Callable[[Paper], list[str]]) -> dict[str, list[Paper]]:
    names = {name for paper in papers for name in keys(paper)}
    return {name: [p for p in papers if name in keys(p)] for name in sorted(names)}


def held_up(p: Paper) -> str:
    beyond = f" Beyond the paper's setup: {counts(p.main.beyond)}." if p.main.beyond else ""
    return f"**[{p.main.word}](SCORING.md).** {p.main.tested}.{beyond}"


def readme_table(papers: list[Paper]) -> str:
    rows = [
        f"| [{p.title}]({p.folder}/) <br> {p.byline}, {p.venue} {p.year} "
        f"| {p.finding} <br> {held_up(p)} [Results]({p.folder}/RESULTS.md) "
        f"| {p.download}, {p.time} |"
        for p in papers
    ]
    head = "| Paper | What came out | First download, and time on four cores |\n|---|---|---|\n"
    return head + "\n".join(rows)


def catalog_page(papers: list[Paper]) -> str:
    lines = [
        "# Catalog",
        "",
        "The rebuilt papers by [conference or journal](#by-conference-or-journal), [topic](#by-topic),",
        "[year](#by-year) and [how they held up](#by-how-they-held-up). Written by `catalog.py`;",
        "change a paper's `paper.toml` or its notebook instead.",
    ]
    for heading, groups in facets(papers):
        lines += ["", f"## By {heading.lower()}"]
        for name, members in groups.items():
            lines += ["", f"### {name}", ""]
            for p in members:
                lines.append(f"- [{p.title}]({p.folder}/), {p.byline}, {p.venue} {p.year}")
    lines += [
        "",
        "## By how they held up",
        "",
        "[SCORING.md](SCORING.md) says what each word means.",
    ]
    # Papers come newest first, and a stable sort keeps that among equals.
    most_tested = sorted(papers, key=lambda p: -p.main.own.total())
    for word in WORDS:
        if members := [p for p in most_tested if p.main.word == word]:
            lines += ["", f"### {word}", ""]
            lines += [f"- [{p.title}]({p.folder}/), {p.main.tested}" for p in members]
    return "\n".join(lines) + "\n"


def facets(papers: list[Paper]) -> list[tuple[str, dict[str, list[Paper]]]]:
    years = grouped(papers, lambda p: [str(p.year)])
    return [
        ("Conference or journal", grouped(papers, lambda p: [p.venue])),
        ("Topic", grouped(papers, lambda p: p.topics)),
        ("Year", dict(reversed(years.items()))),
    ]


def main() -> None:
    papers = [read(notebook.parent) for notebook in ROOT.glob("*/notebook.toml")]
    papers.sort(key=lambda p: (-p.year, p.title))

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start, end = "<!-- papers: written by catalog.py -->\n\n", "\n\n<!-- end of papers -->"
    before, rest = readme.split(start)
    after = rest.split(end)[1]
    pages = {
        ROOT / "README.md": before + start + readme_table(papers) + end + after,
        ROOT / "CATALOG.md": catalog_page(papers),
    }

    stale = [
        path.relative_to(ROOT).as_posix()
        for path, text in pages.items()
        if not path.exists() or path.read_text(encoding="utf-8") != text
    ]
    if sys.argv[1:] == ["--check"]:
        if stale:
            sys.exit(f"Out of date: {', '.join(stale)}. Run: uv run catalog.py")
        return
    for path, text in pages.items():
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
