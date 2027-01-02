## Two ways to learn how things move

A system is a set of places $q$ and momenta $p$. To foretell it, one has to know how fast each of
them changes. A network can give those slopes **directly**. Or it can give one number, $H(q, p)$,
and the slopes follow from it, by Hamilton's equations:

$$\frac{dq}{dt} = \frac{\partial H}{\partial p}, \qquad \frac{dp}{dt} = -\frac{\partial H}{\partial q}.$$

Whatever $H$ the network comes up with, a path that follows these slopes never changes it. In nature
that number is the **energy**. This notebook adds a third network, which is told less: only that
places move with the momentum, and not that anything is kept.

They learn from short, noisy runs of a spring and of a pendulum.
