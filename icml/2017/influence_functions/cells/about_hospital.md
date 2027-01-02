## Four children among twenty thousand

The paper's first use for this is to find out why a model fails on some people. It teaches a model
which patients with diabetes will be back in hospital within 30 days, and leaves only four children
among the 20,000 it learns from, three of whom came back. The model then expects nearly every other
child to come back too. Which patients made it think so?

The data has 101,766 stays in 130 hospitals in the United States, 161 of them by children under ten.
The paper drew its 20,000 first, and had 24 children in them. Here the 20,000 are drawn around the
four, and all the other children are new ones to ask about.

One choice matters. The model sees 159 columns, and most of them are a 1 or a 0, such as whether
this is a child. Here every column is brought to the same spread first, which makes the 1 of
something rare into a large number. The paper does not say what it did, so the table also shows
those columns left as 1 and 0, with the weights held back as firmly, and 10 and 100 times less.
