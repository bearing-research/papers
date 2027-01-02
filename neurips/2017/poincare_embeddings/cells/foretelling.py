# @name Links left out
# @timeout 14400
# One link in twenty is left out of the learning, as long as it has neither a top nor a noun with
# nothing below it, as in the paper, and the places have to put it ahead of strangers.
in_use = np.zeros(len(words), bool)
in_use[links[:, 1]] = True
middling = in_use[links[:, 0]] & (depth[links[:, 1]] > 0)
left_out = middling & (
    np.random.default_rng(1).random(len(links)) < 0.05 * len(links) / middling.sum()
)
kept_links, asked_links = links[~left_out], links[left_out]
kept_begins, asked_begins = (starts_of(some, len(words)) for some in (kept_links, asked_links))
asked_nouns = np.flatnonzero(np.diff(asked_begins))
asked_nouns = np.random.default_rng(2).permutation(asked_nouns)[:5000]
LINK_RUNS = {
    ("ball", 10): 300,
    ("ball", 5): 300,
    ("flat with a shift", 10): 300,
    ("flat with a shift", 5): 300,
    ("flat, free", 10): 300,
    ("flat, free", 5): 300,
    ("flat, kept in", 10): 100,
    ("flat, kept in", 5): 100,
}


def foretold(run):
    space, factors = run
    kind, most, size = SPACES[space]
    places, shift = embed(kind, kept_links, len(words), size, factors, LINK_RUNS[run], most=most)
    return judged(kind, places, shift, asked_nouns, links, begins, asked_links, asked_begins)


with ThreadPoolExecutor(4) as pool:
    found = pool.map(foretold, LINK_RUNS)
link_runs = pd.DataFrame(
    [(*run, *scores) for run, scores in zip(LINK_RUNS, found, strict=True)],
    columns=["space", "dimensions", "MAP", "mean rank"],
).sort_values(["dimensions", "space"], ignore_index=True)
print(f"{len(asked_links):,} links left out of {middling.sum():,} that could be")
link_runs
