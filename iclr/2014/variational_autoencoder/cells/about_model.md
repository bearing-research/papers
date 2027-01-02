## A picture from a few hidden numbers

Suppose every picture of a digit was drawn from a handful of hidden numbers: how slanted, how
thick, which digit. A *decoder* turns such numbers, $z$, into a picture $x$. To teach it you would
need to know which $z$ each picture came from, and nobody does. Working it out exactly means going
over every possible $z$.

The paper lets a second network guess. This *encoder* looks at a picture and says where its $z$
probably lies: a middle and a spread for each hidden number. Then both learn at once, by going up on

$$\mathcal{L}(x) = \mathbb{E}_{z \sim q(z|x)}\big[\log p(x|z)\big] - D_{KL}\big(q(z|x)\,\|\,p(z)\big)
\le \log p(x)$$

The first part asks that the picture can be drawn again from the guess. The second asks that the
guesses stay close to a standard normal, so that numbers drawn from one give good pictures. The
whole is never above the true log probability of the picture, so it is called a lower bound.

One thing stood in the way. The guess is drawn at random, and there is no slope through a draw. The
paper writes the draw as $z = \text{middle} + \text{spread} \cdot \epsilon$, with the randomness
kept apart in $\epsilon$. Now there is one. [Rezende and others](https://arxiv.org/abs/1401.4082)
found the same at the same time.
