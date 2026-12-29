# /// script
# requires-python = ">=3.12"
# ///
"""Write the catalog from each paper's paper.toml: the README's table, CATALOG.md and docs/index.html.

uv run catalog.py            # after adding a paper or changing its paper.toml or results
uv run catalog.py --check    # fail if any of the three is out of date
"""

import re
import sys
import tomllib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from html import escape
from pathlib import Path

ROOT = Path(__file__).parent
ON_GITHUB = "https://github.com/bearing-research/papers/blob/main"
# A notebook's table of statements has a verdict in its last column, in one of these words.
VERDICTS = {
    "holds": "holds",
    "True": "holds",
    "in part": "in part",
    "does not hold": "does not hold",
    "False": "does not hold",
}
STATEMENTS = re.compile(r"^\| the paper says \| here \|.*\n\| ---.*\n((?:\|.*\n)+)", re.MULTILINE)
MAIN_CLAIMS = re.compile(r"^\| main claim \| where \|.*\n\| ---.*\n((?:\|.*\n)+)", re.MULTILINE)
# The least and the most a test of a main claim can come to; SCORING.md explains the score.
POINTS = {"holds": (1, 1), "in part": (0.5, 0.5), "does not hold": (0, 0), "not tested": (0, 1)}


@dataclass(frozen=True)
class Score:
    value: int
    lowest: int
    highest: int

    def __str__(self) -> str:
        return f"{self.value} of 100 (could be {self.lowest} to {self.highest})"


def score(rows: list[str]) -> Score | None:
    """Out of 100, from a table of main claims, or None when too few of them were tested."""
    own, beyond = ([row.split("|")[column].strip() for row in rows] for column in (4, 6))
    if own.count("not tested") > len(own) / 2:
        return None
    points = [POINTS[mark] for mark in own + beyond]
    lowest, highest = (100 * sum(ends) / len(points) for ends in zip(*points, strict=True))
    return Score(round((lowest + highest) / 2), round(lowest), round(highest))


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
    tally: Counter[str]
    score: Score | None

    @property
    def byline(self) -> str:
        if len(self.authors) > 5:
            return f"{self.authors[0]} and {len(self.authors) - 1} others"
        return " and ".join(filter(None, [", ".join(self.authors[:-1]), self.authors[-1]]))

    @property
    def checked(self) -> str:
        kinds = {"holds": "hold", "in part": "hold in part", "does not hold": "do not hold"}
        said = ", ".join(f"{self.tally[k]} {words}" for k, words in kinds.items() if self.tally[k])
        return f"{self.tally.total()} statements checked: {said}"


def read(folder: Path) -> Paper:
    about = tomllib.loads((folder / "paper.toml").read_text(encoding="utf-8"))
    results = (folder / "RESULTS.md").read_text(encoding="utf-8")
    table, main_claims = STATEMENTS.search(results), MAIN_CLAIMS.search(results)
    if table is None:
        sys.exit(f"{folder.name}/RESULTS.md has no table that starts: | the paper says | here |")
    if main_claims is None:
        sys.exit(f"{folder.name}/RESULTS.md has no table that starts: | main claim | where |")
    tally = Counter(VERDICTS[row.split("|")[-2].strip()] for row in table[1].splitlines())
    return Paper(folder=folder.name, tally=tally, score=score(main_claims[1].splitlines()), **about)


def grouped(papers: list[Paper], keys: Callable[[Paper], list[str]]) -> dict[str, list[Paper]]:
    names = {name for paper in papers for name in keys(paper)}
    return {name: [p for p in papers if name in keys(p)] for name in sorted(names)}


def readme_table(papers: list[Paper]) -> str:
    rows = [
        f"| [{p.title}]({p.folder}/) <br> {p.byline}, {p.venue} {p.year} "
        f"| {p.finding} <br> [Score](SCORING.md): {p.score or 'not enough tested yet'}. "
        f"{p.checked}. [Results]({p.folder}/RESULTS.md) "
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
        "[year](#by-year) and [score](#by-score). Written by `catalog.py`; change a paper's `paper.toml` instead.",
    ]
    for heading, groups in facets(papers):
        lines += ["", f"## By {heading.lower()}"]
        for name, members in groups.items():
            lines += ["", f"### {name}", ""]
            for p in members:
                lines.append(f"- [{p.title}]({p.folder}/), {p.byline}, {p.venue} {p.year}")
    lines += ["", "## By score", "", "How the main claims [held up when tested](SCORING.md).", ""]
    for p in sorted(papers, key=lambda p: p.score.value if p.score else -1, reverse=True):
        lines.append(f"- [{p.title}]({p.folder}/), {p.score or 'not enough tested yet'}")
    return "\n".join(lines) + "\n"


def facets(papers: list[Paper]) -> list[tuple[str, dict[str, list[Paper]]]]:
    years = grouped(papers, lambda p: [str(p.year)])
    return [
        ("Conference or journal", grouped(papers, lambda p: [p.venue])),
        ("Topic", grouped(papers, lambda p: p.topics)),
        ("Year", dict(reversed(years.items()))),
    ]


def web_page(papers: list[Paper], template: str) -> str:
    filters = "\n".join(
        f'<fieldset data-facet="{key}"><legend>{heading}</legend>'
        + "".join(f'<button type="button" value="{escape(n)}">{escape(n)}</button>' for n in groups)
        + "</fieldset>"
        for key, (heading, groups) in zip(("venue", "topic", "year"), facets(papers), strict=True)
    )
    return template.replace("<!-- filters -->", filters).replace(
        "<!-- papers -->", "\n".join(entry(p) for p in papers)
    )


def entry(p: Paper) -> str:
    dots = "".join(
        f'<i class="{kind.replace(" ", "-")}"></i>' * p.tally[kind]
        for kind in ("holds", "in part", "does not hold")
    )
    topics = "|".join(p.topics)
    return f"""<li data-venue="{escape(p.venue)}" data-year="{p.year}" data-topic="{escape(topics)}">
<p class="where">{escape(p.venue)} <span>{p.year}</span></p>
<div>
<h2><a href="{ON_GITHUB}/{p.folder}/RESULTS.md">{escape(p.title)}</a></h2>
<p class="by">{escape(p.byline)}</p>
<p>{escape(p.finding)}</p>
<p class="tally"><span aria-hidden="true">{dots}</span>{escape(p.checked)}</p>
<p class="more"><a href="{escape(p.link)}">The paper</a> <a href="{ON_GITHUB}/{p.folder}/README.md">The notebook</a>
<span>{escape(p.download)} to download, {escape(p.time)} to run</span></p>
</div></li>"""


def main() -> None:
    papers = [read(notebook.parent) for notebook in ROOT.glob("*/notebook.toml")]
    papers.sort(key=lambda p: (-p.year, p.title))

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    start, end = "<!-- papers: written by catalog.py -->\n\n", "\n\n<!-- end of papers -->"
    before, rest = readme.split(start)
    after = rest.split(end)[1]
    template = (ROOT / "catalog.html").read_text(encoding="utf-8")
    pages = {
        ROOT / "README.md": before + start + readme_table(papers) + end + after,
        ROOT / "CATALOG.md": catalog_page(papers),
        ROOT / "docs" / "index.html": web_page(papers, template),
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
