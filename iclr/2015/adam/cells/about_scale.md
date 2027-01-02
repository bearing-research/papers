## Multiply the gradients

Adam divides by the size of past gradients, so their scale should not matter, not even if each
weight has a scale of its own. The small number epsilon in that division, 0.00000001, sets a
limit. Where is it?
