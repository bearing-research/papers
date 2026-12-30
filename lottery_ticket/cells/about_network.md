## The network, and how it is pruned

The network has 784 pixels coming in, layers of 300 and 100 neurons, and ten answers: 266,200
weights in all. It learns with Adam from 60 pictures at a time, as in the paper.

One round goes like this. Train the network. In each layer, drop the fifth of the weights that
ended up closest to 0, a tenth in the last layer. Put every weight that is left back to the value it
had before any training. What is left is a *ticket*. Train it, and go on. After 15 rounds 3.6% of
the weights are left.

Every 200 steps the network is checked on 5,000 pictures set aside. The step with the lowest loss on
those is its *best step*, where training would stop early. The paper uses it for how fast a network
learns.
