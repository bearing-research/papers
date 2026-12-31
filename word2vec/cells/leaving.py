# @name How much to leave out
# @timeout 3600
# None, and 0.0001, are in the table above.
bars = pd.DataFrame(
    [
        {"left out above a share of": f"{part:.0e}"} | scored(right, minutes)
        for part in (1e-3, 1e-5)
        for _, minutes, right in [judged(Way(), leave_out=part)]
    ]
)
bars.round(1)
