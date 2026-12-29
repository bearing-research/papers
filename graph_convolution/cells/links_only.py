# @name Does it use the words too?
# @timeout 900
# The same model, told only which paper is which and nothing of its words.
jobs = [
    (name, split, papers, seed)
    for name, g in graphs.items()
    for seed in range(RUNS)
    for split, papers in {
        "the paper's": (g["train"], g["validation"], g["test"]),
        "random": random_split(g["label"], seed),
    }.items()
]
itself = {
    d: sp.identity(len(g["label"]), dtype=np.float32, format="csr") for d, g in graphs.items()
}
passing = {d: propagation(g["links"], GCN) for d, g in graphs.items()}
with ThreadPoolExecutor(os.cpu_count()) as pool:
    running = [
        pool.submit(train, itself[d], passing[d], graphs[d]["label"], papers, seed)
        for d, _, papers, seed in jobs
    ]
blind = pd.DataFrame(
    [(d, split, done.result()[0]) for (d, split, *_), done in zip(jobs, running, strict=True)],
    columns=["dataset", "split", "links_only"],
)
both = runs[(runs["model"] == GCN) & (runs["seed"] < RUNS)]
words_help = pd.DataFrame(
    {
        "links_only": blind.groupby(["split", "dataset"])["links_only"].mean(),
        "links_and_words": both.groupby(["split", "dataset"])["accuracy"].mean(),
    }
)
words_help["words_add"] = words_help["links_and_words"] - words_help["links_only"]
words_help = words_help.round(1).reset_index()
words_help
