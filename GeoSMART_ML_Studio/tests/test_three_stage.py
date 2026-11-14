import unittest
import numpy as np
import pandas as pd
from core.engine import validate_bundle, train_and_predict, metrics

class ThreeStageTests(unittest.TestCase):
    def test_three_stage_metrics_and_prediction_rows(self):
        rng=np.random.default_rng(27)
        n=120
        coarse=pd.DataFrame({'X':rng.uniform(70,72,n),'Y':rng.uniform(30,32,n),'date':'2019-01','NDVI':rng.uniform(0,1,n),'LST':rng.normal(295,4,n)})
        coarse['lwe_thickness']=8+10*coarse.NDVI-0.1*coarse.LST+rng.normal(0,1,n)
        fine=coarse.drop(columns='lwe_thickness').copy()
        bundle=validate_bundle(coarse,fine)
        res=train_and_predict(bundle,'2019-01',bundle.predictors,'Random Forest',{'trees':50,'depth':5,'leaf':2},validation='Random 80/20',seed=7)
        self.assertEqual(len(res['training'])+len(res['heldout']),n)
        self.assertEqual(len(res['overall']),n)
        self.assertEqual(set(res['stage_metrics']),{'Training (80%)','Testing (20%)','Overall (100%)'})
        for stage,key in [('Training (80%)','training'),('Testing (20%)','heldout'),('Overall (100%)','overall')]:
            df=res[key]
            self.assertEqual(res['stage_metrics'][stage]['N'],len(df))
            self.assertAlmostEqual(res['stage_metrics'][stage]['RMSE'],metrics(df.observed.to_numpy(),df.predicted.to_numpy())['RMSE'])
        self.assertAlmostEqual(res['metrics']['RMSE'],res['stage_metrics']['Testing (20%)']['RMSE'])
