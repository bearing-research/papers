# SHAP, rebuilt

*A Unified Approach to Interpreting Model Predictions* (Lundberg and Lee, NeurIPS 2017,
[arXiv:1705.07874](https://arxiv.org/abs/1705.07874)): to explain one prediction of any model, share
it out among the things the model was told, by a fair rule from game theory. Kernel SHAP, Max SHAP,
DeepLIFT before and after, LIME and Shapley sampling, written out in NumPy and JAX, and tested as in
the paper. Then it asks what happens when columns go together.

The first run downloads 12 MB. The rest takes about ten minutes on four cores.

![What four methods say makes this an 8 and not a 3, and the digit without those pixels](results/2.png)

## What came out

| | Kernel SHAP | LIME | Its rival in the paper |
|---|---|---|---|
| Off by, tree with 10 columns, 200 questions | 16% of all credit | 33% | random orders 32% |
| The same, 1,000 questions | 7% | 28% | random orders 14% |
| Off by, 3 of 100 columns, 200 questions | 4% | 215% | random orders 62% |
| The same, 1,000 questions | 1% | 80% | random orders 24% |
| The sick patient: 1, 1, 0 as people say | 1, 1, 0 | -1.02, -1.08, -0.05 | |
| Three men and 5 dollars: 3, 2, 0 as people say | 3, 2, 0 | 1.91, 0.94, -0.04 | first DeepLIFT 5, 0, 0 |
| Turning an 8 into a 3, log-odds move by | 32.5 | 32.1 | DeepLIFT 28.2, after 28.4 |

- **The lasso does most of the work.** On the tree with 100 columns, Kernel SHAP first drops most of
  them, a step that the paper names only in passing. Without it, it is off by 607% after 200
  questions. And LIME with the same step is off by 15%, not 215%.
- **LIME does get nearer with more questions** on that tree, from 215 to 80%, though it stays far
  off.
- **LIME is almost as good on digits.** Pixels picked by chance move the network by 12.8, by slope
  27.8. The new DeepLIFT is not clearly better than the first.
- **One way back through the network** is more than a thousand times as fast as Kernel SHAP, and the
  two pictures correlate at 0.86.
- **For trees, use the authors' later method.** Their library gives our exact values to six digits,
  in millionths of a second.
- **When columns go together, the definition and the practice part ways.** The paper defines SHAP by
  what the model expects given what is known, and computes it as if columns had nothing to do with
  each other. For 40 real patients the two put the same column first in 60% of cases, and put 31% of
  the credit on different columns. This has been shown before, by Janzing, by Sundararajan and
  Najmi, and by Aas.

Not tested: what people say, which is taken from the paper's figure.

## What it shows

- **Any model as a game.** A method is given one function, from what is known to an answer, so the
  same four methods explain trees, a story and a network.
- **`# @fetch`** keeps the downloads, and `# @timeout` gives the long test its time.
- **Caching.** The 50,000 questions for each picture are asked once. Change a figure or a claim and
  nothing runs again.

## Data

[MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges, and the
diabetes table of Efron, Hastie, Johnstone and Tibshirani (2004), which comes with scikit-learn.
