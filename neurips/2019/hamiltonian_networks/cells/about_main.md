## Did the paper hold up?

Its main claims were listed, with the marks to pass, before the first result. Where this notebook is
not quite like the paper:

- **Averages.** Each network learns from five starts, or from three for two bodies and for pictures,
  each on data of its own. The paper shows one start.
- **The pictures are drawn by the notebook**, and not by OpenAI's Gym: a light rod on black, of 28
  by 28 points, that swings as Gym's pendulum does.
- **The real pendulum is missing.** Its data come from the web pages of *Science*, which this
  notebook could not reach.
- **Fixed steps.** The runs are worked out with small even steps in double precision, not with steps
  that adapt.

A cell that says *not tested* is one where there was nothing simple to add.
