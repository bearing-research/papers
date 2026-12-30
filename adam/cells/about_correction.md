## Is the correction needed?

Adam's two running means start at zero, so at first they are too small, and Adam divides that out.
The paper switched this off while training a variational autoencoder, a network that learns to
draw digits. This does the same on 10,000 digits for ten passes. A step size with no point blew
up, or ended above 260.
