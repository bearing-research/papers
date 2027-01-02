## A model with four settings

Logistic regression reads digits, and has four settings: its rate, its penalty, how many digits it
takes at a time, and how often it goes over all of them. To let every way search many times, all
2,160 combinations are worked out once. A search may only try these, and each try then takes no
time.

The time that each would have taken is kept too. More passes take longer, so a search that minds the
clock should find good settings sooner.
