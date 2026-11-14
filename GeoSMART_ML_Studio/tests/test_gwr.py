import unittest
import numpy as np
import pandas as pd
from core.engine import validate_bundle, train_and_predict

class GWRTests(unittest.TestCase):
    def test_end_to_end_gwr(self):
        rng=np.random.default_rng(6)
        n=110
        coarse=pd.DataFrame({'X':rng.uniform(70,71,n),'Y':rng.uniform(30,31,n),'date':'2019-01','NDVI':rng.random(n),'LST':rng.normal(290,3,n)})
        coarse['lwe_thickness']=5+coarse.NDVI*10+coarse.LST*.3+rng.normal(0,.5,n)
        fine=coarse.drop(columns='lwe_thickness').copy()
        bundle=validate_bundle(coarse,fine)
        result=train_and_predict(bundle,'2019-01',bundle.predictors,'GWR',{'gwr_neighbors':35,'gwr_ridge':.01},validation='Spatial blocks',correction='Linear')
        self.assertEqual(len(result['fine']),n)
        self.assertTrue(np.isfinite(result['fine']['downscaled']).all())
        self.assertTrue(np.isfinite(result['metrics']['RMSE']))
