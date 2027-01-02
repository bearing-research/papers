# @name Seven ways at four sizes
# @timeout 10800
FACTORS = (8, 16, 32, 64)
WAYS = {"BPR": bpr, "eALS": eals, "plain product": product}
ways_judged, products, passes_taken = {}, {}, {}
jobs = [(way, factors) for factors in FACTORS for way in WAYS] + [
    ("plain product", 3 * factors) for factors in FACTORS
]
with ThreadPoolExecutor(4) as pool:
    for job, (_, judged_, number, kept) in zip(
        jobs, pool.map(lambda job: WAYS[job[0]](job[1], *tuned[job[0]]), jobs), strict=True
    ):
        ways_judged[job], products[job], passes_taken[job] = judged_, kept, number

networks = {}
for factors in FACTORS:
    keys = jax.random.split(jax.random.key(factors), 3)
    kinds = {"GMF": (True, None), "MLP": (False, 3), "NeuMF from scratch": (True, 3)}
    for key, (way, parts) in zip(keys, kinds.items(), strict=True):
        net, number, judged_ = taught(begin(key, factors, *parts), 0.001)
        networks[way, factors], passes_taken[way, factors] = net, number
        ways_judged[way, factors] = judged_
    halves = joined(networks["GMF", factors], networks["MLP", factors])
    net, number, judged_ = taught(halves, 0.01, most=10, adam=False)
    networks["NeuMF", factors], passes_taken["NeuMF", factors] = net, number
    ways_judged["NeuMF", factors] = judged_
by_size = pd.DataFrame(
    [
        {"way": way, "factors": f, "hits": hits, "gain": gain}
        for (way, f), (hits, gain) in ways_judged.items()
    ]
)
by_size.pivot_table(index="way", columns="factors", values="hits").round(3).reset_index()
