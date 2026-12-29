# Papers, rebuilt

Older papers from top conferences, rebuilt as notebooks that run. Each one starts from public
data, writes the paper's method out in short Python, and checks the paper's own numbers. Then
it asks something the paper does not.

| Paper | What came out |
|---|---|
| [Equality of Opportunity in Supervised Learning](equal_opportunity/) <br> Hardt, Price and Srebro, NeurIPS 2016 | The four profit figures come within 0.7 of a point, and all eight statements checked hold. Infer race from the neighborhood instead, and the price of fairness changes. <br> [Results](equal_opportunity/RESULTS.md) |
| [Semi-Supervised Classification with Graph Convolutional Networks](graph_convolution/) <br> Kipf and Welling, ICLR 2017 | The scores come within half a point on the paper's split. On Cora, 90 of 100 random splits give a lower one, and the best of the seven models is clear only on Pubmed. <br> [Results](graph_convolution/RESULTS.md) |
| [On Calibration of Modern Neural Networks](network_calibration/) <br> Guo, Pleiss, Sun and Weinberger, ICML 2017 | The simple fix still works, and 50 labelled images do most of it. Of four networks from 2021 on, three are not sure enough, where the paper's were too sure. <br> [Results](network_calibration/RESULTS.md) |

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

| | First download | Time on four cores |
|---|---|---|
| `equal_opportunity` | 2.5 MB | under a minute |
| `graph_convolution` | 10 MB | about four minutes |
| `network_calibration` | 39 MB | about two minutes |

## Use one

Each notebook ends with how to put your own data or model into it, and each paper's `cells/`
holds its method as plain Python functions. Cite the paper for its ideas, and this repository
for the check.

Something here that is wrong, or unfair to a paper? Please
[open an issue](https://github.com/bearing-research/papers/issues).

## Add or change one

After a change to a notebook, record its results again:

```bash
uv run record.py equal_opportunity
```

A paper belongs here when its data is public and fetched by address, when it runs on a laptop
in minutes, and when it checks the paper's own numbers. What was already known about a paper
is credited where it comes up.

## License

The code is under the [Apache License 2.0](LICENSE). The data belongs to its publishers; each
paper's README says where it comes from.
