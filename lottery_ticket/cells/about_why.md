## What makes a ticket win?

Three more, to take the ticket apart:

- **Only the signs.** Each weight starts with the sign it had, and a new random size. Zhou and
  others [asked this in 2019](https://arxiv.org/abs/1905.01067), and found that the sign is what
  counts.
- **As many for each pixel.** Each pixel, and each neuron, keeps as many weights as it has in the
  ticket, but they go to neurons drawn at random. The ticket then only says which pixels are
  worth looking at, not how to combine them.
- **Pruned once.** The whole network is trained and pruned a single time, down to the same size.
  This one is the paper's.
