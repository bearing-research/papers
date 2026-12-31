## Finding wrong labels

People label mail as spam or not, and make mistakes. Which ones should somebody look at again? The
usual answer is the ones the model finds hardest, those with the largest loss. The paper's answer is
the ones with the most influence on their own loss: how much worse would the model do on this very
mail, had it not learned from it?

A tenth of the labels are turned round. Then a part of the mail is looked at, wrong labels are put
right, and the model learns again. The mail is one Enron employee's, as in the paper, split anew
into 4,138 to learn from and 1,034 new.

For this model the formula has a short form. With $p$ the chance the model gives the wrong answer
for a mail, and $h$ how hard that mail pulls on its own prediction, between 0 and 1, its influence
on itself goes as $h \cdot p / (1 - p)$.
