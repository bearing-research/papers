# @name Only a thousand digits to learn from
# @timeout 3600
def one_of_few(latent):
    size = best_size(by_bound, learn_x[:1000], latent)
    path = learn(by_bound, learn_x[:1000], new_x, latent, 4, size, looks=20)[1]
    return path.assign(latent=latent)


few = pd.concat(side_by_side(one_of_few, (20, 200)), ignore_index=True)
few_table = few.pivot(index="millions", columns="latent", values=["learned from", "new"])
few_table.columns = [f"{which}, {latent}" for which, latent in few_table.columns]
few_table.reset_index().round(1)
