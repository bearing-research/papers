## Digits

Now the answer is one of ten digits. The networks have three layers of 200, as in the paper. Four
things are compared, all with 1, 5 and 10 networks or passes.

- **Networks** that differ only in their random start and in the order of the pictures.
- **Pushed pictures.** Each picture is learned from twice, the second time after a tiny step in the
  direction that hurts the network most.
- **Noise.** The same with a tiny step in a random direction.
- **Dropout**, with 0.1 or 0.5 of the numbers left out.
