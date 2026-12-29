## Beyond the paper's test

Two changes to the test, one at a time.

**Clothes instead of digits.** [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
has the same number of pictures, of the same size, and is harder. The ten tasks are shuffled
the same way. EWC gets the best of the learning rates 0.1 to 0.5 and the strengths 3, 30 and
300 from short trials.

**Digits two at a time.** Nothing is shuffled. The first task is to tell 0 from 1, the next 2
from 3, and so on, and at the end the network must name any of the ten. Each way is
run three times, because where EWC ends depends a lot on where it starts. Its springs go up to
100 million, past the strength that does best. That EWC fails here is known ([van de Ven and Tolias, 2019](https://arxiv.org/abs/1904.07734)).
