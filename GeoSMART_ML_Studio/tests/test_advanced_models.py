import numpy as np
from sklearn.base import clone
from core.engine import make_model

def test_new_models():
    rng=np.random.default_rng(7)
    x=rng.normal(size=(75,5)); x[:,-2]=72+x[:,-2]; x[:,-1]=31+x[:,-1]
    y=x[:,0]*2-x[:,1]+rng.normal(size=75)*.2
    params={'trees':50,'leaf':2,'depth':5,'learning_rate':.05,'rfgwr_neighbors':30,'rfgwr_anchors':8,'rfgwr_local_weight':.7}
    for name in ['Extra Trees','CatBoost','RFgwr']:
        model=make_model(name,params)
        model.fit(x,y)
        assert np.isfinite(model.predict(x[:8])).all()
        clone(model).fit(x,y)
