## A start that is good for learning

A network needs many examples because it starts from nothing. The paper asks for a better start: one
from which a few examples and a step or two of plain learning are enough. How do you find it? Try it
out. Take a task, take a step on a few examples of it, and see how well that did on others. Then move
the start so that the step would have done better, and go on to the next task.

That is all there is to it, so it works for any network that learns by slopes. This is what *model
agnostic* means. The slope of the start goes through the step itself, so it needs second derivatives.

The first tasks are sine waves, each with its own height and shift. The rival is the usual way: one
network that learned from the same waves, all at once.
