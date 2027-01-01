## Use it

- **Your own data.** `fit_linear((x, y), (x_new, y_new), "Adam", passes=20)` trains a logistic
  regression at ten step sizes at once, with steps that shrink and without. `x` is an array or a
  sparse matrix of 32-bit floats with a row for each example, `y` whole numbers from 0.
- **Your own method.** Write it as the ones in *Five ways to take a step*, add it to `METHODS`,
  and pass its name.
- **Before you compare methods**, look at what the step size does over time as well as at its
  value. Search both for every method, or the comparison may be about the schedule.
- **If your gradients are tiny**, not far above epsilon's 0.00000001, make epsilon smaller or scale
  them up.
- **Cite the paper** for the method: Kingma and Ba, *Adam: A Method for Stochastic Optimization*,
  ICLR 2015. Cite this notebook for the check.

*Data: MNIST, by LeCun, Cortes and Burges, from the copy PyTorch uses; the
[Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) (Maas et al., 2011)
from [Stanford NLP's copy](https://huggingface.co/datasets/stanfordnlp/imdb) on Hugging Face.*
