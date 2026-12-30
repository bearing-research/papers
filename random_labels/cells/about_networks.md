## Labels that mean nothing

Take 50,000 photos of airplanes, cats, trucks and seven other things. Throw the labels away, and
give each photo a new one at random. Nothing is left to learn. A network can still get every
training photo right, but only by remembering them one by one.

The paper trains Inception, AlexNet and two plain networks this way. This notebook has the two
plain ones: one layer of 512 units, and three of them. The recipe is the paper's: each photo's
middle 28 x 28 pixels, gradient descent with a momentum of 0.9, and a rate that starts at 0.01 and
shrinks by 5% with each pass. The paper does not give its batch size or its weight decay. Here
they are 128 and 0.0005.

Training stops when 99% of the photos are right for the small network (the paper's own gets to
99.3% on random labels) and 99.9% for the large one, or after 70 passes. Each is trained once.
