## Normalize what goes into each layer

For each neuron, take what it is about to receive for the 60 digits at hand. Subtract their mean,
divide by their spread, and then let the network learn a scale and a shift of its own:

$$y = \gamma\,\frac{x - \mu_{\text{batch}}}{\sigma_{\text{batch}}} + \beta$$

When it is used on new digits one at a time, the mean and spread of the digits it learned from take
the place of the batch's. That is all there is to **batch normalization**. The slopes are taken
through the mean and the spread too, which the paper shows to matter.
