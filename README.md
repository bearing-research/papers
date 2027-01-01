# Papers, rebuilt

Older papers from top conferences, rebuilt as notebooks that run. Each one starts from public
data, writes the paper's method out in short Python, and checks the paper's own numbers. Then
it asks something the paper does not.

<!-- papers: written by catalog.py -->

| Paper | What came out | First download, and time on four cores |
|---|---|---|
| [WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents](webshop/) <br> Shunyu Yao, Howard Chen, John Yang and Karthik Narasimhan, NeurIPS 2022 | The shop, its score and the authors' trained shoppers come out as in the paper: the best one buys exactly the right thing in 30% of trips. A few lines of code that open ten products and match words do it in 47%. With 1,000 other products in place of a million, all of them buy the right thing more often, so a score from a small shop does not compare with one from the whole. <br> **[Held up](SCORING.md).** 6 of 7 main claims tested: 6 hold. Beyond the paper's setup: 1 does not hold. [Results](webshop/RESULTS.md) | 7 GB, about an hour |
| [The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks](lottery_ticket/) <br> Jonathan Frankle and Michael Carbin, ICLR 2019 | A network with 21% of its weights learns 44% sooner than the whole one, and better, if they start where they started before. Most of that is in the signs of the first weights, not their sizes. Digits and clothes only, not photos. <br> **[Held up](SCORING.md).** 6 of 8 main claims tested: 6 hold. Beyond the paper's setup: 4 hold. [Results](lottery_ticket/RESULTS.md) | 42 MB, about 55 minutes |
| [Neural Ordinary Differential Equations](neural_odes/) <br> Ricky T. Q. Chen, Yulia Rubanova, Jesse Bettencourt and David Duvenaud, NeurIPS 2018 | Learning through its solver takes the same memory however many steps that takes. With a quarter of the weights it reads digits a little worse than a residual network, 1.20% wrong against 0.92%. One block used six times in place of the solver does as well as it. <br> **[Mixed](SCORING.md).** 8 of 8 main claims tested: 3 hold, 3 hold in part, 2 do not hold. Beyond the paper's setup: 2 do not hold. [Results](neural_odes/RESULTS.md) | 12 MB, about two and a half hours |
| [On the Convergence of Adam and Beyond](adam_convergence/) <br> Sashank J. Reddi, Satyen Kale and Sanjiv Kumar, ICLR 2018 | Adam does walk to the worst point of the paper's small problem, and so does the Adam people use every day, unless it remembers for long enough. On digits and photos the fix gains little. <br> **[Mixed](SCORING.md).** 7 of 8 main claims tested: 4 hold, 2 hold in part, 1 does not hold. Beyond the paper's setup: 2 hold in part. [Results](adam_convergence/RESULTS.md) | 155 MB, about 40 minutes |
| [The Case for Learned Index Structures](learned_index/) <br> Tim Kraska, Alex Beutel, Ed H. Chi, Jeffrey Dean and Neoklis Polyzotis, SIGMOD 2018 | A learned index is 3 to 13 times smaller than a B-tree, and 1.3 to 2.0 times as fast in a loop over many keys. If each lookup has to wait for the last, it is clearly faster on one set of keys in three. As a hash function it helps only where keys come in runs. The phishing filter saves more memory than the paper says. <br> **[Mixed](SCORING.md).** 5 of 6 main claims tested: 2 hold, 3 hold in part. Beyond the paper's setup: 3 hold, 2 do not hold. [Results](learned_index/RESULTS.md) | 330 MB, about 25 minutes |
| [A Unified Approach to Interpreting Model Predictions](shap_values/) <br> Scott M. Lundberg and Su-In Lee, NeurIPS 2017 | SHAP shares out a prediction as people do, and gets near the true shares with far fewer questions than its rival. On digits LIME is almost as good. But SHAP is computed as if columns had nothing to do with each other, and on one real table that puts 31% of the credit on other columns than the paper's own definition does. <br> **[Mostly held up](SCORING.md).** 6 of 6 main claims tested: 4 hold, 2 hold in part. Beyond the paper's setup: 1 holds, 1 does not hold. [Results](shap_values/RESULTS.md) | 12 MB, about ten minutes |
| [Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks](maml/) <br> Chelsea Finn, Pieter Abbeel and Sergey Levine, ICML 2017 | A start that is learned for it lets a network pick up a new wave from five points, and name 96.5% of new handwritten characters right after one drawing, where the paper has 98.7%. But an ordinary network that compares gets 93%, and a walker that learned all places at once finds a new one just as soon. <br> **[Mixed](SCORING.md).** 6 of 8 main claims tested: 3 hold, 2 hold in part, 1 does not hold. Beyond the paper's setup: 1 holds, 1 holds in part, 1 does not hold. [Results](maml/RESULTS.md) | 16 MB, about an hour |
| [On Calibration of Modern Neural Networks](network_calibration/) <br> Chuan Guo, Geoff Pleiss, Yu Sun and Kilian Weinberger, ICML 2017 | The simple fix still works. On CIFAR 50 labelled images do most of it, but on two networks that were hardly off 50 make it worse. Of four networks from 2021 on, three are not sure enough, where the paper's were too sure. <br> **[Mostly held up](SCORING.md).** 3 of 5 main claims tested: 2 hold, 1 holds in part. Beyond the paper's setup: 1 holds, 1 holds in part, 1 does not hold. [Results](network_calibration/RESULTS.md) | 39 MB, about two minutes |
| [Overcoming Catastrophic Forgetting in Neural Networks](catastrophic_forgetting/) <br> James Kirkpatrick and 13 others, PNAS 2017 | It works on the paper's test, and so does filling the same memory with old pictures. On clothes instead of digits it falls well behind them, and on digits learned two at a time it fails. The ten Atari games, half of the paper, are not tested. <br> **[Held up](SCORING.md).** 5 of 6 main claims tested: 5 hold. Beyond the paper's setup: 1 holds, 1 holds in part, 1 does not hold. [Results](catastrophic_forgetting/RESULTS.md) | 42 MB, about ten minutes |
| [Prototypical Networks for Few-shot Learning](prototypical_networks/) <br> Jake Snell, Kevin Swersky and Richard Zemel, NeurIPS 2017 | Naming a new character by the nearest average works: 94.8% right among twenty after one drawing of each, where the paper has 96.0%. Much of its lead over matching networks goes once their cosine is multiplied by ten, but not all. <br> **[Mostly held up](SCORING.md).** 4 of 7 main claims tested: 2 hold, 2 hold in part. Beyond the paper's setup: 2 hold, 1 does not hold. [Results](prototypical_networks/RESULTS.md) | 16 MB, about an hour |
| [Semi-Supervised Classification with Graph Convolutional Networks](graph_convolution/) <br> Thomas Kipf and Max Welling, ICLR 2017 | The scores come within half a point on the paper's split. On Cora, 90 of 100 random splits give a lower one, and the best of the seven models is clear only on Pubmed. <br> **[Mostly held up](SCORING.md).** 4 of 5 main claims tested: 2 hold, 2 hold in part. Beyond the paper's setup: 1 holds, 1 holds in part. [Results](graph_convolution/RESULTS.md) | 10 MB, about four minutes |
| [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](deep_ensembles/) <br> Balaji Lakshminarayanan, Alexander Pritzel and Charles Blundell, NeurIPS 2017 | Five copies of a network, each taught from its own random start, make fewer mistakes than one and know better when they do not know. They beat dropout on seven of eight tables and on digits. A single network with as many weights as the five is hardly better than a small one. Its tests on street numbers and ImageNet were not repeated. <br> **[Mixed](SCORING.md).** 7 of 8 main claims tested: 3 hold, 4 hold in part. Beyond the paper's setup: 2 hold, 3 hold in part. [Results](deep_ensembles/RESULTS.md) | 60 MB, about 40 minutes |
| [Understanding Black-box Predictions via Influence Functions](influence_functions/) <br> Pang Wei Koh and Percy Liang, ICML 2017 | A formula says what a model would do had it not seen one example. For a simple classifier it is as good as exact, and for a small network the correlation is 0.91. For large groups of examples it can say less than half of what happens. Its tests on photos were not repeated. <br> **[Held up](SCORING.md).** 7 of 9 main claims tested: 7 hold. Beyond the paper's setup: 2 hold, 1 holds in part. [Results](influence_functions/RESULTS.md) | 66 MB, about 40 minutes |
| [Understanding Deep Learning Requires Rethinking Generalization](random_labels/) <br> Chiyuan Zhang, Samy Bengio, Moritz Hardt, Benjamin Recht and Oriol Vinyals, ICLR 2017 | Plain networks do learn 50,000 random labels by heart, and with right labels regularization hardly matters. With 40% of the labels made random it does: the best strength halves the error of a kernel that learns from 8,000 digits, from 10.7% to 5.4%. Its convolutional networks are not tested. <br> **[Held up](SCORING.md).** 5 of 7 main claims tested: 5 hold. Beyond the paper's setup: 1 holds, 2 do not hold. [Results](random_labels/RESULTS.md) | 155 MB, about twenty minutes |
| ["Why Should I Trust You?": Explaining the Predictions of Any Classifier](lime/) <br> Marco Tulio Ribeiro, Sameer Singh and Carlos Guestrin, KDD 2016 | LIME finds the words a simple model used, and helps tell which predictions to trust. But its 97% for decision trees counts the whole review as found where LIME has no answer, and without that it is 86 to 88%. <br> **[Mostly held up](SCORING.md).** 6 of 8 main claims tested: 3 hold, 3 hold in part. Beyond the paper's setup: 2 hold, 1 holds in part, 2 do not hold. [Results](lime/RESULTS.md) | 108 MB, about 30 minutes |
| [Equality of Opportunity in Supervised Learning](equal_opportunity/) <br> Moritz Hardt, Eric Price and Nathan Srebro, NeurIPS 2016 | The four profit figures come within 0.7 of a point. Infer race from the neighborhood instead, and the price of fairness changes. <br> **[Held up](SCORING.md).** 2 of 3 main claims tested: 2 hold. Beyond the paper's setup: 1 holds, 1 holds in part. [Results](equal_opportunity/RESULTS.md) | 2.5 MB, under a minute |
| [Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings](word_embeddings/) <br> Tolga Bolukbasi, Kai-Wei Chang, James Zou, Venkatesh Saligrama and Adam Kalai, NeurIPS 2016 | The fix does what the paper says, and costs 6 to 7 points on analogies about family. People's stereotypes of occupations can still be learned from the debiased words, a little less well than before. <br> **[Held up](SCORING.md).** 9 of 9 main claims tested: 9 hold. Beyond the paper's setup: 3 hold, 1 holds in part, 2 do not hold. [Results](word_embeddings/RESULTS.md) | 120 MB, about three minutes |
| [Adam: A Method for Stochastic Optimization](adam/) <br> Diederik P. Kingma and Jimmy Ba, ICLR 2015 | Adam is at or near the best on each test, but does not pull ahead of AdaGrad on a network. AdaGrad falls behind it on digits only because its steps are shrunk twice, and a well-tuned SGD is 4% behind on film reviews, not 45%. <br> **[Mixed](SCORING.md).** 6 of 8 main claims tested: 3 hold, 2 hold in part, 1 does not hold. Beyond the paper's setup: 3 hold in part, 1 does not hold. [Results](adam/RESULTS.md) | 53 MB, about 50 minutes |
| [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](batch_normalization/) <br> Sergey Ioffe and Christian Szegedy, ICML 2015 | It makes networks forgive a poor choice: at 30 times the best rate it still reads 97% of digits, where a plain one only guesses, and eight layers of sigmoids learn. With well-chosen rates it is hardly faster on digits, but three times as fast on small photos. Steady inputs, the reason the paper gives, are not why. <br> **[Mixed](SCORING.md).** 4 of 8 main claims tested: 3 hold in part, 1 does not hold. Beyond the paper's setup: 2 hold, 1 holds in part, 2 do not hold. [Results](batch_normalization/RESULTS.md) | 155 MB, about an hour |
| [Explaining and Harnessing Adversarial Examples](adversarial_examples/) <br> Ian Goodfellow, Jonathon Shlens and Christian Szegedy, ICLR 2015 | One small step fools a network on every digit, and training on such pictures brings that down to 13%. But forty smaller steps, no further from the picture, bring it back to 99.7%, and a network for coarser pictures is hardly safer, if at all. Digits and clothes only, not photos. <br> **[Mostly held up](SCORING.md).** 10 of 12 main claims tested: 8 hold, 2 hold in part. Beyond the paper's setup: 1 holds, 1 holds in part, 4 do not hold. [Results](adversarial_examples/RESULTS.md) | 42 MB, about an hour |
| [Auto-Encoding Variational Bayes](variational_autoencoder/) <br> Diederik P. Kingma and Max Welling, ICLR 2014 | A pair of networks learns to guess a few hidden numbers behind a picture and to draw it from them, and beats the older wake and sleep with every number of hidden numbers tried. Spare ones do not make it learn by heart, but they do cost a little. Its test on pictures of a face was not repeated. <br> **[Mostly held up](SCORING.md).** 6 of 7 main claims tested: 5 hold, 1 holds in part. Beyond the paper's setup: 2 hold, 1 holds in part. [Results](variational_autoencoder/RESULTS.md) | 42 MB, about an hour |
| [Generative Adversarial Nets](generative_adversarial_nets/) <br> Ian Goodfellow and 7 others, NeurIPS 2014 | Two networks playing against each other do learn to make digits, without copying any. They score 164 where the paper has 225, and one of three games ends in the same few dots each time. A list of averages scores higher than real digits do, so the score itself says little. <br> **[Mixed](SCORING.md).** 7 of 8 main claims tested: 1 holds, 3 hold in part, 3 do not hold. Beyond the paper's setup: 1 holds in part, 1 does not hold. [Results](generative_adversarial_nets/RESULTS.md) | 12 MB, about 40 minutes |
| [Distributed Representations of Words and Phrases and their Compositionality](word2vec/) <br> Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg Corrado and Jeffrey Dean, NeurIPS 2013 | Words get rows of numbers from the company they keep, and sums of them answer questions. On 20 million words of Wikipedia, fifty times less than the paper had, its ways to learn hardly differ and more text helps far more. Skipping frequent words makes learning twice as fast. A table of plain counts comes close to it. <br> **[Mixed](SCORING.md).** 8 of 8 main claims tested: 1 holds, 6 hold in part, 1 does not hold. Beyond the paper's setup: 1 holds in part. [Results](word2vec/RESULTS.md) | 420 MB, about an hour |
| [Practical Bayesian Optimization of Machine Learning Algorithms](bayesian_optimization/) <br> Jasper Snoek, Hugo Larochelle and Ryan P. Adams, NeurIPS 2012 | The method finds good settings in few tries: on the paper's own table for a model of topics, half of the searches have the best of 288 after 16. Minding the clock helps too. Two of its refinements, averaging over the model's own settings and the Matern kernel, gain nothing certain here. <br> **[Mixed](SCORING.md).** 7 of 8 main claims tested: 3 hold, 1 holds in part, 3 do not hold. Beyond the paper's setup: 2 hold, 1 does not hold. [Results](bayesian_optimization/RESULTS.md) | 10 MB, about an hour |
| [Isolation Forest](isolation_forest/) <br> Fei Tony Liu, Kai Ming Ting and Zhi-Hua Zhou, ICDM 2008 | The paper's numbers come back almost to the digit. But a histogram for each column does nearly as well on 29 other tables, small samples are faster and seldom better, and a high score can still be a useless list: on ForestCover 6 of the first 100 rows are anomalies. <br> **[Mostly held up](SCORING.md).** 6 of 6 main claims tested: 4 hold, 2 hold in part. Beyond the paper's setup: 2 hold, 3 do not hold. [Results](isolation_forest/RESULTS.md) | 15 MB, about ten minutes |
| [Random Features for Large-Scale Kernel Machines](random_features/) <br> Ali Rahimi and Benjamin Recht, NeurIPS 2007 | A few hundred random columns or a few dozen random grids let a simple straight-line method learn 55 to 356 times as fast as the kernel machine they stand in for, on the larger data. They are 0.4 to 2.4 points behind it. Today's boosted trees do better on all four kinds of data tried. <br> **[Mixed](SCORING.md).** 7 of 7 main claims tested: 3 hold, 4 hold in part. Beyond the paper's setup: 1 holds in part. [Results](random_features/RESULTS.md) | 84 MB, about an hour |

<!-- end of papers -->

Browse them by [conference or journal](CATALOG.md#by-conference-or-journal),
[topic](CATALOG.md#by-topic), [year](CATALOG.md#by-year) or
[how they held up](CATALOG.md#by-how-they-held-up). [SCORING.md](SCORING.md) says what "held up"
and the other words mean.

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
topics and what came out. Use a topic another paper has where one fits. The table above and
[CATALOG.md](CATALOG.md) are written from those files. The checks on a pull request run the papers
it changes, and all of them once a month.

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
