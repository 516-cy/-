import numpy as np
from scripts.check_similarity import transform,nearest,corr


def test_transform_search_keeps_queries_separate():
    rng=np.random.default_rng(20261224)
    x=rng.integers(0,256,size=(4,128,128),dtype=np.uint8)
    bank=np.stack([transform(x[3],4),transform(x[0],2),transform(x[1],5),transform(x[2],7)])
    picked,codes,s=nearest(x,bank)
    assert picked==[1,2,3,0]
    assert codes==[2,5,7,4]
    assert min(s)>.9999
    assert all(corr(transform(q,op),bank[j])>.9999 for q,j,op in zip(x,picked,codes))
