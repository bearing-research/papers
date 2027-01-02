# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "strata-notebook @ git+https://github.com/bearing-research/strata@d385cb6154c88143aa8ed6c8a2bc91ce2689848c",
# ]
# ///
"""Run a paper's notebook and write what it gave to its RESULTS.md, so it reads on GitHub.

uv run record.py neurips/2016/equal_opportunity
"""

import base64
import re
import subprocess
import sys
from pathlib import Path

from strata.notebook.export import ExportOptions, export_notebook

# The export puts a picture inside the page, which GitHub does not show; it becomes a file.
PICTURE = re.compile(r'<img src="data:image/png;base64,([A-Za-z0-9+/=]+)" alt="([^"]*)">')


def record(paper: Path) -> None:
    subprocess.run(["strata", "run", str(paper)], check=True)

    pictures = paper / "results"
    pictures.mkdir(exist_ok=True)
    for old in pictures.glob("*.png"):
        old.unlink()
    written = 0

    def to_file(match: re.Match[str]) -> str:
        nonlocal written
        written += 1
        name = f"{written}.png"
        (pictures / name).write_bytes(base64.b64decode(match[1]))
        return f"![{match[2]}](results/{name})"

    page = export_notebook(paper, ExportOptions(include_readme=False, max_table_rows=25))
    (paper / "RESULTS.md").write_text(PICTURE.sub(to_file, page), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: uv run record.py <paper> ...")
    for name in sys.argv[1:]:
        record(Path(name))
