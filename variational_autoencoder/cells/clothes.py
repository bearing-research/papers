# @name Clothes in place of digits
# @fetch clothes_train https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/train-images-idx3-ubyte.gz
# @fetch clothes_test https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/t10k-images-idx3-ubyte.gz
# @timeout 3600
worn, new_worn = pictures(clothes_train, 0)[:50000], pictures(clothes_test, 1)


def one_wardrobe(latent, way):
    size = best_size(WAYS[way], worn, latent)
    path = learn(WAYS[way], worn, latent, 5, size, new=new_worn, looks=10)[1]
    return path.assign(latent=latent, way=way)


worn_asked = [(latent, way) for latent in (200, 20, 3) for way in WAYS]
clothes = side_by_side(one_wardrobe, *zip(*worn_asked, strict=True))
clothes = pd.concat(clothes, ignore_index=True)
clothes[clothes["millions"] == 5].pivot(
    index="latent", columns="way", values="new"
).reset_index().round(1)
