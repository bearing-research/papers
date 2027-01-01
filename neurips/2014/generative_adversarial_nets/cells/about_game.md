## The game

One network, the **maker**, turns random noise into something. Another, the **judge**, is shown real
things and made ones, and says how likely each is to be real. The judge learns to tell them apart,
and the maker learns to be taken for real. Nobody ever tells the maker what a real thing looks like.
All it gets is the slope of the judge's answer.

As written, the maker lowers $\log(1 - D)$, where $D$ is what the judge says of a made thing. The
paper has it raise $\log D$ in place of that, which asks for the same but pushes harder while the
judge still sees through everything.
