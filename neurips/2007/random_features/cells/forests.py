# @name Every forest there is
# @timeout 7200
PARTS = (1, 2, 5, 10, 25, 50)
x, y, new_x, new_y = DATA["forests"]
SIZES = [len(x) // 2**halved for halved in (5, 4, 3, 2, 1)]
wide = {way: best_setting("forests", way, learn=130000, judge=20000) for way in ("waves", "grids")}


def one_forest(way, count, rows, seed=0):
    kind, setting = Fourier if way == "waves" else Binning, wide[way]
    start = perf_counter()
    learned = Quick(kind, count, setting["width"], setting["hold"], seed).fit(x[:rows], y[:rows])
    seconds = perf_counter() - start
    wrong = error("forests", learned.predict(new_x), new_y)
    return {"way": way, "count": count, "rows": rows, "error": wrong, "seconds": seconds}


asked = [("grids", count, len(x)) for count in PARTS]
asked += [("grids", 50, rows) for rows in SIZES]
with threadpool_limits(1):
    forests = [one_forest(*what) for what in asked]
with threadpool_limits(4):
    forests.append(one_forest("waves", 5000, len(x)))
forests = pd.DataFrame(forests)
forests.round({"error": 2, "seconds": 0})
