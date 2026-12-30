## The network

The paper's network for digits: two hidden layers of 240 maxout units, each the largest of five
weighted sums, trained with dropout. Take the hidden layers away and what is left is softmax, the
simplest classifier there is.

An attack needs one thing more than training does. Backpropagation says how the loss changes with
each weight; carried one step further, it says how the loss changes with each pixel.
