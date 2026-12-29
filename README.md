# Papers, rebuilt

Older papers from top conferences, rebuilt as notebooks that run. Each one starts from public
data, writes the paper's method out in short Python, and checks the paper's own numbers. Then
it asks something the paper does not.

<!-- papers: written by catalog.py -->

| Paper | What came out | First download, and time on four cores |
|---|---|---|
| [On Calibration of Modern Neural Networks](network_calibration/) <br> Chuan Guo, Geoff Pleiss, Yu Sun and Kilian Weinberger, ICML 2017 | The simple fix still works, and 50 labelled images do most of it. Of four networks from 2021 on, three are not sure enough, where the paper's were too sure. <br> [Score](SCORING.md): 55 of 100 (could be 35 to 75). 9 statements checked: 3 hold, 6 hold in part. [Results](network_calibration/RESULTS.md) | 39 MB, about two minutes |
| [Semi-Supervised Classification with Graph Convolutional Networks](graph_convolution/) <br> Thomas Kipf and Max Welling, ICLR 2017 | The scores come within half a point on the paper's split. On Cora, 90 of 100 random splits give a lower one, and the best of the seven models is clear only on Pubmed. <br> [Score](SCORING.md): 65 of 100 (could be 40 to 90). 6 statements checked: 4 hold, 2 hold in part. [Results](graph_convolution/RESULTS.md) | 10 MB, about four minutes |
| [Equality of Opportunity in Supervised Learning](equal_opportunity/) <br> Moritz Hardt, Eric Price and Nathan Srebro, NeurIPS 2016 | The four profit figures come within 0.7 of a point. Infer race from the neighborhood instead, and the price of fairness changes. <br> [Score](SCORING.md): 75 of 100 (could be 58 to 92). 8 statements checked: 8 hold. [Results](equal_opportunity/RESULTS.md) | 2.5 MB, under a minute |

<!-- end of papers -->

Browse them by [conference or journal](CATALOG.md#by-conference-or-journal),
[topic](CATALOG.md#by-topic), [year](CATALOG.md#by-year) or [score](CATALOG.md#by-score). The
score is how a paper's main claims held up when we tested them, and
[SCORING.md](SCORING.md) says how it is worked out.

`RESULTS.md` is the whole notebook as it ran, code, tables and figures, so nothing needs
installing to read one. Every notebook has a table of what the paper says, what came out
here, and whether the statement holds, holds in part or does not.

## Run one

The notebooks run in [Strata](https://github.com/bearing-research/strata), which keeps each
cell's result, so a change runs only what depends on it. They need Strata 0.12, which is not
released yet. Until it is, install it from GitHub, with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install "strata-notebook @ git+https://github.com/bearing-research/strata"
git clone https://github.com/bearing-research/papers
strata run papers/equal_opportunity
```

That runs a notebook in the terminal, with the package versions its `uv.lock` names. To open
one in the browser before the release, run
[Strata from source](https://github.com/bearing-research/strata/blob/main/docs/getting-started/installation.md#from-source).

## Use one

Each notebook ends with how to put your own data or model into it, and each paper's `cells/`
holds its method as plain Python functions. Cite the paper for its ideas, and this repository
for the check.

Something here that is wrong, or unfair to a paper? Please
[open an issue](https://github.com/bearing-research/papers/issues).

## Add or change one

After a change to a notebook, record its results again, then write the catalog:

```bash
uv run record.py equal_opportunity
uv run catalog.py
```

A new paper needs a `paper.toml` in its folder, which says where and when it was published, its
topics and what came out, and a line in `.github/workflows/papers.yml` so that the checks run
it. Use a topic another paper has where one fits. The table above, [CATALOG.md](CATALOG.md) and
the web page in `docs/` are all written from those files.

Its notebook ends with a table of the paper's main claims, which the score is worked out from.
Write that list down before the first result, from the paper's abstract, contributions,
conclusion and main table, and keep the claims that cannot be tested on it. Copy the
`main_claims` cell of a paper that has one, and see [SCORING.md](SCORING.md).

A paper belongs here when its data is public and fetched by address, when it runs on a laptop
in minutes, and when it checks the paper's own numbers. What was already known about a paper
is credited where it comes up.

## License

The code is under the [Apache License 2.0](LICENSE). The data belongs to its publishers; each
paper's README says where it comes from.
