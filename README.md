# Papers, rebuilt

Older papers from top conferences, rebuilt as notebooks that run. Each one starts from public
data, writes the paper's method out in short Python, and checks the paper's own numbers. Then
it asks something the paper does not.

Browse all of them by [conference or journal](CATALOG.md#by-conference-or-journal),
[topic](CATALOG.md#by-topic), [year](CATALOG.md#by-year) or
[how they held up](CATALOG.md#by-how-they-held-up). [SCORING.md](SCORING.md) says what "held up"
and the other words mean. These are the newest:

<!-- papers: written by catalog.py -->

| Paper | What came out | First download, and time on four cores |
|---|---|---|
| [Neural Ordinary Differential Equations](neurips/2018/neural_odes/) <br> Ricky T. Q. Chen, Yulia Rubanova, Jesse Bettencourt and David Duvenaud, NeurIPS 2018 | Learning through its solver takes the same memory however many steps that takes. With a quarter of the weights it reads digits a little worse than a residual network, 1.20% wrong against 0.92%. One block used six times in place of the solver does as well as it. <br> **[Mixed](SCORING.md).** 8 of 8 main claims tested: 3 hold, 3 hold in part, 2 do not hold. Beyond the paper's setup: 2 do not hold. [Results](neurips/2018/neural_odes/RESULTS.md) | 12 MB, about an hour and a half |
| [Prototypical Networks for Few-shot Learning](neurips/2017/prototypical_networks/) <br> Jake Snell, Kevin Swersky and Richard Zemel, NeurIPS 2017 | Naming a new character by the nearest average works: 94.8% right among twenty after one drawing of each, where the paper has 96.0%. Much of its lead over matching networks goes once their cosine is multiplied by ten, but not all. <br> **[Mostly held up](SCORING.md).** 4 of 7 main claims tested: 2 hold, 2 hold in part. Beyond the paper's setup: 2 hold, 1 does not hold. [Results](neurips/2017/prototypical_networks/RESULTS.md) | 16 MB, about an hour |
| [Practical Bayesian Optimization of Machine Learning Algorithms](neurips/2012/bayesian_optimization/) <br> Jasper Snoek, Hugo Larochelle and Ryan P. Adams, NeurIPS 2012 | The method finds good settings in few tries: on the paper's own table for a model of topics, half of the searches have the best of 288 after 16. Minding the clock helps too. Two of its refinements, averaging over the model's own settings and the Matern kernel, gain nothing certain here. <br> **[Mixed](SCORING.md).** 7 of 8 main claims tested: 3 hold, 1 holds in part, 3 do not hold. Beyond the paper's setup: 2 hold, 1 does not hold. [Results](neurips/2012/bayesian_optimization/RESULTS.md) | 10 MB, about an hour |
| [On the Convergence of Adam and Beyond](iclr/2018/adam_convergence/) <br> Sashank J. Reddi, Satyen Kale and Sanjiv Kumar, ICLR 2018 | Adam does walk to the worst point of the paper's small problem, and so does the Adam people use every day, unless it remembers for long enough. On digits and photos the fix gains little. <br> **[Mixed](SCORING.md).** 7 of 8 main claims tested: 4 hold, 2 hold in part, 1 does not hold. Beyond the paper's setup: 2 hold in part. [Results](iclr/2018/adam_convergence/RESULTS.md) | 155 MB, about 40 minutes |
| [A Unified Approach to Interpreting Model Predictions](neurips/2017/shap_values/) <br> Scott M. Lundberg and Su-In Lee, NeurIPS 2017 | SHAP shares out a prediction as people do, and gets near the true shares with far fewer questions than its rival. On digits LIME is almost as good. But SHAP is computed as if columns had nothing to do with each other, and on one real table that puts 31% of the credit on other columns than the paper's own definition does. <br> **[Mostly held up](SCORING.md).** 6 of 6 main claims tested: 4 hold, 2 hold in part. Beyond the paper's setup: 1 holds, 1 does not hold. [Results](neurips/2017/shap_values/RESULTS.md) | 12 MB, about ten minutes |
| [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](icml/2015/batch_normalization/) <br> Sergey Ioffe and Christian Szegedy, ICML 2015 | It makes networks forgive a poor choice: at 30 times the best rate it still reads 97% of digits, where a plain one only guesses, and eight layers of sigmoids learn. With well-chosen rates it is hardly faster on digits, but three times as fast on small photos. Steady inputs, the reason the paper gives, are not why. <br> **[Mixed](SCORING.md).** 4 of 8 main claims tested: 3 hold in part, 1 does not hold. Beyond the paper's setup: 2 hold, 1 holds in part, 2 do not hold. [Results](icml/2015/batch_normalization/RESULTS.md) | 155 MB, about an hour |
| [Generative Adversarial Nets](neurips/2014/generative_adversarial_nets/) <br> Ian Goodfellow and 7 others, NeurIPS 2014 | Two networks playing against each other do learn to make digits, without copying any. They score 164 where the paper has 225, and one of three games ends in the same few dots each time. A list of averages scores higher than real digits do, so the score itself says little. <br> **[Mixed](SCORING.md).** 7 of 8 main claims tested: 1 holds, 3 hold in part, 3 do not hold. Beyond the paper's setup: 1 holds in part, 1 does not hold. [Results](neurips/2014/generative_adversarial_nets/RESULTS.md) | 12 MB, about 40 minutes |
| [Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks](icml/2017/maml/) <br> Chelsea Finn, Pieter Abbeel and Sergey Levine, ICML 2017 | A start that is learned for it lets a network pick up a new wave from five points, and name 96.5% of new handwritten characters right after one drawing, where the paper has 98.7%. But an ordinary network that compares gets 93%, and a walker that learned all places at once finds a new one just as soon. <br> **[Mixed](SCORING.md).** 6 of 8 main claims tested: 3 hold, 2 hold in part, 1 does not hold. Beyond the paper's setup: 1 holds, 1 holds in part, 1 does not hold. [Results](icml/2017/maml/RESULTS.md) | 16 MB, about an hour |
| [Distributed Representations of Words and Phrases and their Compositionality](neurips/2013/word2vec/) <br> Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg Corrado and Jeffrey Dean, NeurIPS 2013 | Words get rows of numbers from the company they keep, and sums of them answer questions. On 20 million words of Wikipedia, fifty times less than the paper had, its ways to learn hardly differ and more text helps far more. Skipping frequent words makes learning twice as fast. A table of plain counts comes close to it. <br> **[Mixed](SCORING.md).** 8 of 8 main claims tested: 1 holds, 6 hold in part, 1 does not hold. Beyond the paper's setup: 1 holds in part. [Results](neurips/2013/word2vec/RESULTS.md) | 420 MB, about an hour |
| [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](neurips/2017/deep_ensembles/) <br> Balaji Lakshminarayanan, Alexander Pritzel and Charles Blundell, NeurIPS 2017 | Five copies of a network, each taught from its own random start, make fewer mistakes than one and know better when they do not know. They beat dropout on seven of eight tables and on digits. A single network with as many weights as the five is hardly better than a small one. Its tests on street numbers and ImageNet were not repeated. <br> **[Mixed](SCORING.md).** 7 of 8 main claims tested: 3 hold, 4 hold in part. Beyond the paper's setup: 2 hold, 3 hold in part. [Results](neurips/2017/deep_ensembles/RESULTS.md) | 60 MB, about 40 minutes |

<!-- end of papers -->

A paper is in the folder of its conference or journal and its year, such as
`neurips/2016/equal_opportunity`.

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
strata run papers/neurips/2016/equal_opportunity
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
uv run record.py neurips/2016/equal_opportunity
uv run catalog.py
```

A new paper goes in `<conference or journal>/<year>/<name>`, and a folder keeps its place once it
is there, since others link to it. Its `paper.toml` says where and when it was published, its
topics and what came out. Its `notebook.toml` says when it was rebuilt, with the time of day, and
the ten latest are in the table above. Use a topic [another paper has](CATALOG.md#by-topic) where one fits. That
table and every page of the catalog are written from those files. The checks on a pull request
run the papers it changes, and each paper runs again once a month.

Its notebook ends with a table of the paper's main claims, which says how the paper held up.
Write that list down before the first result, from the paper's abstract, contributions,
conclusion and main table, and keep the claims that cannot be tested on it. Copy the
`main_claims` cell of a paper that has one, and see [SCORING.md](SCORING.md).

A paper belongs here when its data is public and fetched by address, when it runs on a laptop
in minutes, and when it checks the paper's own numbers. What was already known about a paper
is credited where it comes up.

## License

The code is under the [Apache License 2.0](LICENSE). The data belongs to its publishers; each
paper's README says where it comes from.
