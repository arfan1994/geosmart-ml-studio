import unittest
import numpy as np
import pandas as pd
from core.engine import validate_bundle, train_and_predict, rasterize_table, from_csv, read_raster_zip

class EngineTests(unittest.TestCase):
    def test_training_and_outputs(self):
        rng=np.random.default_rng(42)
        n=150
        x=rng.uniform(65,75,n); y=rng.uniform(25,35,n)
        coarse=pd.DataFrame({'X':x,'Y':y,'date':'2004-04','NDVI':rng.random(n),'LST':rng.normal(300,5,n)})
        coarse['lwe_thickness']=coarse.NDVI*30+(coarse.LST-300)*2+rng.normal(0,2,n)
        fine=coarse.drop(columns=['lwe_thickness']).copy()
        bundle=validate_bundle(coarse,fine)
        params=dict(trees=50,leaf=2,depth=5,learning_rate=.05,svm_c=10.,svm_epsilon=.1,neurons=16)
        res=train_and_predict(bundle,'2004-04',['NDVI','LST'],'Random Forest',params,validation='Random 80/20')
        self.assertEqual(len(res['fine']),n)
        self.assertTrue(np.isfinite(res['fine']['downscaled']).all())
        self.assertEqual(res['metrics']['N'],30)
    def test_wide_geosmart_csv_monthly_import(self):
        import io
        rng=np.random.default_rng(7)
        n=80
        coarse=pd.DataFrame({'X':rng.uniform(69,71,n),'Y':rng.uniform(29,31,n)})
        fine=coarse.copy()
        for date in ('201901','201902','201903'):
            prefix=f'to_202101.{date}_{date}_'
            for df in (coarse,fine):
                df[prefix+'NDVI']=rng.random(n)
                df[prefix+'Air temperature']=rng.normal(290,3,n)
                df[prefix+'lwe_thickness']=rng.normal(0,5,n)
        bundle=from_csv(io.StringIO(coarse.to_csv(index=False)),io.StringIO(fine.to_csv(index=False)))
        self.assertEqual(bundle.dates,['2019-01','2019-02','2019-03'])
        self.assertEqual(bundle.target,'lwe_thickness')
        self.assertEqual(set(bundle.predictors),{'NDVI','Air temperature'})
        self.assertEqual(len(bundle.coarse),n*3)
        params=dict(trees=20,leaf=2,depth=4,learning_rate=.05,svm_c=10.,svm_epsilon=.1,neurons=16)
        result=train_and_predict(bundle,'2019-01',bundle.predictors,'Random Forest',params,validation='Random 80/20')
        self.assertEqual(len(result['fine']),n)

    def test_zip_export_prefix_monthly_import(self):
        import io, zipfile
        from rasterio.io import MemoryFile
        from rasterio.transform import from_origin
        def build_zip(coarse):
            bio=io.BytesIO()
            with zipfile.ZipFile(bio,'w') as z:
                for month in ('201901','201902','201903'):
                    for variable in ('lwe_thickness','NDVI','Air temperature','Elevation'):
                        if not coarse and variable=='lwe_thickness':
                            continue
                        a=np.full((16,16),2.,dtype='float32')
                        with MemoryFile() as mem:
                            with mem.open(driver='GTiff',height=16,width=16,count=1,dtype='float32',crs='EPSG:4326',transform=from_origin(70,32,0.05,0.05)) as dst:
                                dst.write(a,1)
                            content=mem.read()
                        z.writestr(f'exports/to_202101.{month}_{month}_{variable}.tif',content)
            bio.seek(0)
            return bio
        c,cm=read_raster_zip(build_zip(True))
        f,fm=read_raster_zip(build_zip(False))
        b=validate_bundle(c,f,raster_meta={'coarse':cm,'fine':fm})
        self.assertEqual(b.dates,['2019-01','2019-02','2019-03'])
        self.assertEqual(b.target,'lwe_thickness')
        self.assertEqual(set(b.predictors),{'NDVI','Air temperature','Elevation'})
        self.assertEqual(len(b.coarse),3*256)

    def test_regular_grid_export(self):
        df=pd.DataFrame({'X':[70,71,70,71],'Y':[30,30,29,29],'predicted':[1.,2.,3.,4.]})
        tiff=rasterize_table(df,'predicted')
        self.assertTrue(tiff.startswith(b'II') or tiff.startswith(b'MM'))
if __name__=='__main__': unittest.main()
