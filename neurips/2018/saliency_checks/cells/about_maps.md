## Seven maps

- The **slope** says how much the answer would rise if a point were a little brighter.
- The **smoothed slope** is the mean of that over pictures with noise on them (SmoothGrad).
- **Picture times slope**, and **integrated gradients**, which adds up slopes on the way from black
  to the picture, both end with a multiplication by the picture.
- **Guided backpropagation** cuts off what is negative at each layer on the way back.
- **GradCAM** looks at the last maps before the answer, 8 by 8 places, and stretches them.
- **Guided GradCAM** is the last two multiplied.
