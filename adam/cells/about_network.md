## A network with dropout

Two layers of 1,000, with half of the numbers inside left out at random. The paper trained for 200
passes over the digits, and this trains for 15. Each method tries four step sizes for three
passes, and its best two go on to the end. Its AdaDelta, the slowest in the figure, may have had
less tuning: here it gets its step size searched like the others.
