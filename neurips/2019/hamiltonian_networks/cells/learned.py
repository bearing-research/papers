# @name Learn the spring and the pendulum
# @timeout 1800
STEPS = 2000
nets, loss_rows = {}, []
for system, (x, slopes, x_test, slopes_test) in data.items():
    for kind in KINDS:
        net, losses = learn_all(kind, x, slopes, STEPS, None, 1e-4)
        nets[system, kind] = net
        at_end = [
            jax.vmap(lambda n, a, b: off(kind, n, a, b))(net, a, b)
            for a, b in ((x, slopes), (x_test, slopes_test))
        ]
        for start in range(STARTS):
            loss_rows.append(
                {
                    "system": system,
                    "network": kind,
                    "start": start,
                    "loss": float(at_end[0][start]),
                    "test loss": float(at_end[1][start]),
                    "halfway": float(losses[start, STEPS // 2]),
                }
            )
loss_table = pd.DataFrame(loss_rows)
loss_table.groupby(["system", "network"], sort=False).mean().drop(columns="start").reset_index()
