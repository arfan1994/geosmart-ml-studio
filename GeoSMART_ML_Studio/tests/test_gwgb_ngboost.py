import numpy as np
import pytest
from sklearn.base import clone
from core.engine import make_model

def test_gwgb_fit_predict_and_clone():
    rng=np.random.default_rng(12)
    X=rng.normal(size=(85,5))
    X[:,-2]=72+X[:,-2]
    X[:,-1]=31+X[:,-1]
    y=2*X[:,0]-X[:,1]+rng.normal(0,.2,len(X))
    params={'trees':50,'depth':4,'leaf':2,'learning_rate':.05,
            'gwgb_neighbors':30,'gwgb_anchors':6,'gwgb_local_weight':.7}
    model=make_model('GWGB',params)
    model.fit(X,y)
    assert np.isfinite(model.predict(X[:10])).all()
    assert np.isfinite(clone(model).fit(X,y).predict(X[:10])).all()

def test_tabpfn_removed():
    with pytest.raises(ValueError,match='Unsupported model'):
        make_model('TabPFN',{})

def test_ngboost_if_available():
    pytest.importorskip('ngboost')
    rng=np.random.default_rng(4)
    X=rng.normal(size=(70,3)); y=X[:,0]+rng.normal(0,.1,70)
    model=make_model('NGBoost',{'trees':50,'depth':4,'leaf':2,'learning_rate':.05})
    model.fit(X,y)
    assert np.isfinite(model.predict(X[:5])).all()
