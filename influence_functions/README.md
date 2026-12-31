# Understanding Black-box Predictions via Influence Functions, rebuilt

*Understanding Black-box Predictions via Influence Functions* (Koh and Liang, ICML 2017 best paper,
[arXiv:1703.04730](https://arxiv.org/abs/1703.04730)): which of the examples a model learned from
made it say this? A formula from statistics answers that without learning again. Here it is in
NumPy and JAX, checked by really taking the examples out, and then tried where the paper stopped.

The first run downloads 66 MB. The rest takes about 40 minutes on four cores.

![What the formula says would happen to a new digit's loss, against what did](results/1.png)

## What came out

| | The paper | Here |
|---|---|---|
| Simple classifier, said against happened | "matched closely" | correlation above 0.9999 |
| Small convolutional network | correlation 0.86 | 0.91 |
| Loss with a corner, rounded by 0.001 | correlation 0.95 | 0.97 |
| Four children among 20,000 patients, times the next in line | 30 to 40 | 45 or 138, by how columns are scaled |
| Wrong labels found after checking a tenth, by influence and by loss | 62 and 51% | 55 and 45% |

- **The formula holds up,** on every claim that could be tested here. For the network it puts the
  pictures in the right order, but says too much: what happened was about 0.6 times as large.
- **Groups are another matter** *(not in the paper)*. Take out the tenth of the pictures that helped
  a digit the most, and the loss goes up more than twice as much as it says.
  [Koh and others](https://arxiv.org/abs/1905.13289) studied this in 2019.
- **Wrong labels depend on a setting the paper does not give,** how firmly the weights are held
  back.
  Hold them very firmly, and the loss finds more wrong labels than influence does. In between, the
  model tells more new mail right with nothing checked than it does at the setting that fits the
  paper's scores after a tenth is.

Not tested: the paper's photos of dogs and fish, on which it compares two kinds of model and changes
training pictures without anybody seeing it.

## What it shows

- **`# @fetch`** keeps the downloads, and `# @timeout` gives the long cells their time.
- **Caching.** Each trained model and each set of repeats is a stored result. Change a figure or a
  claim, and nothing is learned again.

## Data

[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges. [Diabetes
130-US Hospitals](https://doi.org/10.24432/C5230J) of Clore, Cios, DeShazo and Strack (CC BY 4.0).
[Enron-Spam](https://www2.aueb.gr/users/ion/data/enron-spam/) of Metsis, Androutsopoulos and
Paliouras. The last two come from copies on Hugging Face.
