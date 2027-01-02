## A network with dropout

Two layers of 1,000, with half of the numbers inside left out at random. The paper trained for 200
passes over the digits, and this trains for 50, by which its figure has Adam clearly ahead. Each
method tries four step sizes for three passes, and its best two go on to the end. The paper's
AdaDelta, the slowest in the figure, may have had less tuning: here it gets its step size searched
like the others.
