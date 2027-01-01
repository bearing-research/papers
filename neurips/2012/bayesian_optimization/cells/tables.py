# @name The paper's own tables of results
# @fetch topics_source https://raw.githubusercontent.com/automl/HPOlib/934a377b1c446cf8609c3c4d12a8e9b8f204f0f4/HPOlib/benchmarks/lda_on_grid.py
# @fetch motifs_source https://raw.githubusercontent.com/automl/HPOlib/934a377b1c446cf8609c3c4d12a8e9b8f204f0f4/HPOlib/benchmarks/svm_on_grid.py
import re


def read_numbers(path):
    """The rows of five numbers in this file: three settings, the result and the seconds. Each
    setting becomes its place among the values it can take, from 0 to 1."""
    rows = re.findall(r"\[([-\d., e]+)\]", path.read_text())
    rows = [row for row in (tuple(map(float, r.split(","))) for r in rows) if len(row) == 5]
    table = pd.DataFrame(rows, columns=["a", "b", "c", "result", "seconds"])
    table = table.drop_duplicates(["a", "b", "c"], keep="last")
    for one in "abc":
        table[one] = (table[one].rank(method="dense") - 1) / (table[one].nunique() - 1)
    return table.reset_index(drop=True)


paper_grids = {"topics": read_numbers(topics_source), "motifs": read_numbers(motifs_source)}
pd.DataFrame(
    [
        {
            "problem": name,
            "settings": len(table),
            "lowest result": table["result"].min(),
            "middle result": table["result"].median(),
            "days for all": table["seconds"].sum() / 86400,
        }
        for name, table in paper_grids.items()
    ]
).round(4)
