# /// script
# requires-python = ">=3.12"
# ///
"""Write analogies.csv: the people's ratings printed in the paper's appendix.

    curl -L https://export.arxiv.org/e-print/1607.06520 | tar xz main.tex
    uv run read_ratings.py main.tex
"""

import csv
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text().split(r"\label{app:analogies}")[1].splitlines()
rows = []
for line in lines:
    parts = [p.strip().replace(r"\_", "_") for p in line.replace(r"\\", "").split("&")]
    if len(parts) == 6 and ":" in parts[0] and not line.startswith("%"):
        rows.append(parts)
with (Path(__file__).parent / "analogies.csv").open("w", newline="") as file:
    out = csv.writer(file, lineterminator="\n")
    out.writerow(["list", "she", "he", "appropriate", "stereotype"])
    for name, at in (("before", 3), ("after", 0)):
        out.writerows([name, *r[at].split(":"), r[at + 1], r[at + 2]] for r in rows)
print(len(rows), "rows of the paper's table")
