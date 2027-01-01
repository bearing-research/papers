## The paper's first test: digits

Three layers of 100 sigmoids learn to read digits for 50,000 steps. The paper does not say how fast
they learn, or how wide their first weights are drawn. So every choice is tried first, on digits
held back, and **the best one for the plain network is used for both**. That gives the network
without normalization the better end of the bargain.

One more network gets noise put back in right after the normalization, as
[Santurkar and others](https://arxiv.org/abs/1805.11604) did in 2018. Its inputs wander again. If
steady inputs are what helps, it should lose what it gained. At the slow rate, where there is most
to lose, that is tried once more.
