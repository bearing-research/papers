## Depth as time

A residual network changes what it holds a little in each layer: $h_{t+1} = h_t + f(h_t)$. Make the
layers many and the changes small, and it becomes a path through time, $dh/dt = f(h, t)$. Then a
**solver** decides how many looks at $f$ it needs, and not the designer.

To learn, one needs the slopes of the loss. The paper gets them from a second path that runs back in
time, the **adjoint**. Nothing of the way there has to be kept in memory.
