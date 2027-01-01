# @name Fewer kinds, another distance, another scale
# @timeout 7200
CHOICES = {
    "prototypes, taught with 5 kinds": (PROTO._replace(kinds=5, games=12), taught_on),
    "prototypes by cosine, 5 shown": (PROTO._replace(nearness="cosine", shown=5), taught_on),
    "matching, cosine times 10, 1 shown": (MATCH._replace(scale=10.0), taught_on),
    "matching, cosine times 10, 5 shown": (MATCH._replace(scale=10.0, shown=5), taught_on),
}
choices = teach_all(CHOICES)
print(f"{len(choices)} networks taught")
