## Which pictures made the model do that?

A model gets a new digit wrong. Which of the 55,000 pictures it learned from are to blame? The
honest way to find out is to take one out, learn again without it and see what changes, 55,000 times
over. The paper's formula guesses all those changes at once, without learning again:

$$\text{loss}(z_\text{new}) \text{ changes by} \approx
\frac{1}{n}\, \nabla L(z_\text{new})^\top H^{-1} \nabla L(z)$$

Here $z$ is the picture taken out. $\nabla L(z)$ is the slope of its loss, the way that picture
pushes the weights, and $H$, the Hessian, says how firmly all the others hold them. Statistics has
had this since the 1970s, as the paper says. New were the shortcuts that make it work for a model
with thousands of weights or more, and what to use it for.

The first test is the paper's own: a softmax classifier on MNIST, five new digits it gets wrong, and
for each of them the 500 pictures that the formula says matter most. Each of those 2,500 is really
taken out.
