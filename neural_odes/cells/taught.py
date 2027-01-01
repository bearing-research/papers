# @name Three ways to read digits
# @timeout 10800
from concurrent.futures import ThreadPoolExecutor

HOWS = ("residual", "one block six times", "flow")
TEACH = 2500
ways = [(how, seed) for seed in range(3) for how in HOWS]
with ThreadPoolExecutor(4) as pool:
    learned = pool.map(lambda one: teach(*one, TEACH), ways)
    readers = dict(zip(ways, learned, strict=True))
read_table = pd.DataFrame(
    [
        {
            "network": how,
            "start": seed,
            "weights": weights_in(net),
            "wrong, %": percent_wrong(net, how),
        }
        for (how, seed), (net, _) in readers.items()
    ]
)
read_table.groupby("network", sort=False)[["weights", "wrong, %"]].mean().round(2).reset_index()
