### A network that has not settled

The formula needs a loss shaped like a bowl, and a model at the bottom of it. A neural network has
neither. The paper tries it all the same on a small one: seven layers, 2,616 numbers to learn, a
tenth of the digits.

It trains for 500,000 steps, and then for 30,000 more without a picture. That is too much for a
notebook, so this one trains for 6,000 steps, goes down further with every digit in view, and then
takes 1,000 more steps without the picture, on the same batches as with it. It asks about three new
digits and the 16 pictures that are said to matter most to each, where the paper takes 100.

The Hessian here leaves out the part that can be negative (Gauss-Newton), and 0.01 is added to it,
as in the paper.
