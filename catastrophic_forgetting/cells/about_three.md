## Three tasks

The paper's tasks are handwritten digits with their pixels shuffled. Each task uses its own
shuffle, so each is as hard as the first, and what the network learned to see in one is no
help in the next. It learns task A, then B, then C, and never sees an old task again.

It is trained in three ways: with nothing to guard the old tasks, with an equal spring on every
weight (the paper calls this L2), and with EWC. The strength of the springs is a choice, so
both kinds get several. The paper gives neither its strengths nor its batch size.

Each way of training also gets the learning rate that suited it best in short trials: 0.5 for
EWC, 0.1 for the others. The trials, here and below, were scored on the test pictures, which
flatters every way a little. The learning rate is not what separates them. At 0.1, EWC still ends
with all three tasks at 96% or more, and equal springs did no better at 0.05, 0.2 or 0.5. Every
network is trained once, so a few tenths of a point mean nothing.
