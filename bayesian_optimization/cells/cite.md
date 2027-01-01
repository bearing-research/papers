## Use it

- **Use it when a try takes longer than a few seconds**, and there are few settings, say under ten.
  Choosing a try takes the method here about a twentieth of a second.
- **One best guess of the belief's own settings will do**, if it is looked for from several places.
  The paper's advice is to average over them, which made no certain difference here.
- **Count the clock** when some settings are much slower than others.
- **Always run tries by chance beside it**, with twice as many. If they do as well, the problem does
  not need more.
- **Ready-made.** [`Ax`](https://ax.dev) and [`BoTorch`](https://botorch.org), or
  [`Optuna`](https://optuna.org), whose usual way is the tree-Parzen method.
- **Cite the paper** for the idea: Snoek, Larochelle and Adams, *Practical Bayesian Optimization of
  Machine Learning Algorithms*, NeurIPS 2012. Cite this notebook for the check.

*Data: [MNIST](https://ossci-datasets.s3.amazonaws.com/mnist/) of LeCun, Cortes and Burges. The
results for topics and motifs are from the paper's authors, by way of
[HPOlib](https://github.com/automl/HPOlib).*
