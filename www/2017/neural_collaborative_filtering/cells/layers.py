# @name How many layers, and do they have to bend?
# @timeout 7200
layer_rows = []
for factors in (16, 32):
    for layers in range(5):
        for bend in (jax.nn.relu, no_bend) if layers == 3 else (jax.nn.relu,):
            if layers == 3 and bend is jax.nn.relu:
                judged_ = ways_judged["MLP", factors]
            else:
                net = begin(jax.random.key(layers), factors, False, layers)
                *_, judged_ = taught(net, 0.001, bend=bend)
            layer_rows.append(
                {
                    "factors": factors,
                    "layers": layers,
                    "bends": bend is jax.nn.relu,
                    "hits": judged_[0],
                    "gain": judged_[1],
                }
            )
layer_table = pd.DataFrame(layer_rows)
layer_table.pivot_table(index=["layers", "bends"], columns="factors", values="hits").round(
    3
).reset_index()
