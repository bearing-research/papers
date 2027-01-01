# @name Which false words?
# @timeout 7200
powers = pd.DataFrame(
    [
        {"power": power, "start": start} | scored(right, minutes)
        for power in (0.0, 1.0)
        for start in range(2)
        for _, minutes, right in [judged(Way(), start, power=power)]
    ]
    + [
        {"power": 0.75, "start": start} | scored(rights["5 false words", True, start], np.nan)
        for start in range(2)
    ]
)
powers.groupby("power")[["grammar", "meaning", "all"]].mean().reset_index().round(1)
