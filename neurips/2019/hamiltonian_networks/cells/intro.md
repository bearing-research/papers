# Hamiltonian Neural Networks, rebuilt

Sam Greydanus, Misko Dzamba and Jason Yosinski, NeurIPS 2019
([paper](https://arxiv.org/abs/1906.01563)).

A network that learns how a pendulum moves will, if left to foretell for long, let it swing higher
and higher or die away. Nothing told it that energy is kept. *Hamiltonian Neural Networks* has a
short remedy: learn one number for each state, the energy, and read every movement off that number.

This notebook writes both kinds of network in JAX and lets them foretell a spring, a pendulum, two
bodies in orbit, and a pendulum seen in pictures only.

**What came out**

- **It keeps the energy, by far.** Over a long run its error is 75 to 4,450 times smaller than that
  of a network that learns the movements directly. From pictures alone it is 28 times smaller.
- **The right energy is not the right place.** After twenty units of time both networks are equally
  far from where the spring and the pendulum really are. They keep the wrong pace.
- **Much of the drift comes from noise.** Learning from clean runs of a spring, the plain network
  keeps the energy just as well.
- **With friction it is the wrong tool.** It cannot lose energy.
- **Running backwards is nothing special.** The plain network can do it as well.
