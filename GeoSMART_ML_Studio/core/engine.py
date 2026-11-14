"""Geo-SMART ML Studio: data ingestion, validation and residual-corrected downscaling."""
from __future__ import annotations
import io, re, zipfile
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone, BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

ENGINE_VERSION = '2026-11-14-gwgb-ngboost-v8'

TARGET_ALIASES = ('lwe_thickness','TWSA','GWSA','target','Observed_TWS')
META = {'x','y','xcoord','ycoord','longitude','latitude','lon','lat','month','date','year','objectid','id','index','unnamed: 0','geometry','_pixel'}
DATE_RE = re.compile(r'(?<!\d)((?:19|20)\d{2})[-_]?((?:0[1-9]|1[0-2]))(?!\d)')

@dataclass
class DataBundle:
    coarse: pd.DataFrame
    fine: pd.DataFrame
    dates: list[str]
    predictors: list[str]
    target: str
    raster_meta: dict | None = None
    warnings: tuple[str,...] = ()

def canonicalize(df):
    df = df.copy()
    ren = {}
    for col in df.columns:
        if col.lower() in ('xcoord','longitude','lon'): ren[col] = 'X'
        if col.lower() in ('ycoord','latitude','lat'): ren[col] = 'Y'
    df = df.rename(columns=ren)
    if 'Month' in df.columns and 'date' not in df.columns:
        # Accept legacy 2-Apr, 02-Apr and YYYY-MM formats
        s = df['Month'].astype(str)
        def parse_month(v):
            try:
                m = re.fullmatch(r'(\d{1,2})-([A-Za-z]{3})', v)
                if m: return f'{2000+int(m.group(1)):04d}-{pd.to_datetime(m.group(2),format="%b").month:02d}'
                return pd.to_datetime(v).strftime('%Y-%m')
            except Exception: return v
        df['date'] = s.map(parse_month)
    if 'date' not in df.columns: df['date'] = 'single-period'
    return df

# Geo-SMART / ArcGIS exports can store multiple YYYYMM_variable columns per pixel.
# Convert these wide tables into one record per pixel and month before ML training.
WIDE_DATE_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(0[1-9]|1[0-2])[_-]+")

def parse_wide_column(column):
    matches = list(WIDE_DATE_RE.finditer(str(column)))
    if not matches:
        return None
    match = matches[-1]  # ArcGIS may prepend export identifiers containing dates.
    variable = str(column)[match.end():].strip(" _.-")
    if not variable:
        return None
    return f"{match.group(1)}-{match.group(2)}", variable

def normalize_wide_csv(df):
    dated = {}
    for column in df.columns:
        parsed = parse_wide_column(column)
        if parsed:
            date, variable = parsed
            if (date, variable) in dated:
                raise ValueError(f"Duplicate variable {variable!r} for {date} in wide CSV.")
            dated[(date, variable)] = column
    # Avoid converting an ordinary long table with a single dated field.
    periods = sorted({d for d, _ in dated})
    if len(periods) < 2 or len(dated) < 4:
        return df, False
    base = ['X', 'Y']
    if not set(base).issubset(df.columns):
        raise ValueError('Wide CSV needs X and Y coordinates.')
    # Keep genuinely static predictors, but discard the original placeholder date.
    static = [c for c in df.columns if c not in dated.values() and c not in ('date','Month')]
    frames = []
    for date in periods:
        month_cols = {variable: col for (d, variable), col in dated.items() if d == date}
        frame = df[static].copy()
        for variable, col in month_cols.items():
            frame[variable] = pd.to_numeric(df[col], errors='coerce')
        frame['date'] = date
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), True

def from_csv(coarse_file, fine_file, target=None):
    coarse, fine = canonicalize(pd.read_csv(coarse_file)), canonicalize(pd.read_csv(fine_file))
    coarse, coarse_wide = normalize_wide_csv(coarse)
    fine, fine_wide = normalize_wide_csv(fine)
    bundle = validate_bundle(coarse, fine, target)
    notes = list(bundle.warnings)
    if coarse_wide or fine_wide:
        notes.append('Automatically converted date-prefixed wide CSV columns into monthly records.')
    bundle.warnings = tuple(notes)
    return bundle

def validate_bundle(coarse, fine, target=None, raster_meta=None):
    for label, df in [('coarse',coarse),('fine',fine)]:
        if not {'X','Y','date'}.issubset(df.columns):
            raise ValueError(f'{label} table requires X, Y, and date (or Month).')
    if target and target not in coarse.columns:
        raise ValueError(f"Response column {target!r} not found after importing. Available columns: {', '.join(coarse.columns[:25])}")
    target = target or next((c for c in TARGET_ALIASES if c in coarse.columns),None)
    if not target: raise ValueError('No GRACE response column detected. Expected lwe_thickness or TWSA after monthly-column conversion.')
    target_aliases_lower = {name.lower() for name in TARGET_ALIASES}
    candidates = [c for c in coarse.columns if c in fine.columns and c != target and c.lower() not in META and c.lower() not in target_aliases_lower and c not in ('X','Y','date')]
    predictors = [c for c in candidates if pd.api.types.is_numeric_dtype(coarse[c]) and pd.api.types.is_numeric_dtype(fine[c])]
    if not predictors: raise ValueError('No matching numeric predictor columns found between coarse and fine data.')
    dates = sorted(set(coarse['date'].astype(str)) & set(fine['date'].astype(str)))
    if not dates: raise ValueError('Coarse and fine datasets have no matching dates.')
    if len(predictors) > 60:
        raise ValueError(f'Import detected {len(predictors)} predictors, which suggests raster filenames were misparsed. Expected a small set of environmental variables. Update core/engine.py and restart the app.')
    if any(DATE_RE.search(str(p)) for p in predictors):
        raise ValueError('Date-coded raster filenames were detected as predictors. Update core/engine.py and restart the app.')
    warnings=[]
    if coarse[['X','Y']].duplicated().any() and len(dates)==1: warnings.append('Repeated coarse XY coordinates found.')
    return DataBundle(coarse, fine, dates, predictors, target, raster_meta, tuple(warnings))

def read_raster_zip(upload, max_pixels=1_000_000):
    """Parse Geo-SMART date_variable.tif ZIP; no manual ArcGIS point conversion."""
    import rasterio
    from rasterio.io import MemoryFile
    bydate={}; meta={}
    with zipfile.ZipFile(upload) as z:
        members=[i for i in z.infolist() if i.filename.lower().endswith(('.tif','.tiff')) and not i.is_dir()]
        if not members: raise ValueError('ZIP contains no GeoTIFF files.')
        if len(members)>500: raise ValueError('ZIP contains more than 500 rasters; split into smaller archives.')
        for info in members:
            name=Path(info.filename).stem
            # Geo-SMART ZIPs may contain an export prefix such as
            # to_202101.201901_201901_NDVI.tif. The *last* valid
            # YYYYMM token identifies the raster month, not the export date.
            matches=list(DATE_RE.finditer(name))
            if not matches: continue
            match=matches[-1]
            date=f'{match.group(1)}-{match.group(2)}'
            variable=name[match.end():].lstrip('_-. ')
            if not variable: continue
            with MemoryFile(z.read(info)) as mem:
                with mem.open() as src:
                    if src.count!=1: raise ValueError(f'{name}: expected one band per GeoTIFF.')
                    if src.width*src.height>max_pixels: raise ValueError(f'{name}: exceeds {max_pixels:,} pixels. Use smaller regional exports.')
                    arr=src.read(1,masked=True).astype('float64').filled(np.nan)
                    if src.crs is None: raise ValueError(f'{name}: missing CRS.')
                    ref=meta.get(date)
                    signature=(src.width,src.height,tuple(src.transform),str(src.crs))
                    if ref and ref['signature']!=signature: raise ValueError(f'{date}: raster grids differ. Align rasters before upload.')
                    if not ref:
                        meta[date]={'signature':signature,'transform':src.transform,'crs':src.crs,'shape':arr.shape}
                    if variable in bydate.setdefault(date,{}): raise ValueError(f'Duplicate raster {date} / {variable}')
                    bydate[date][variable]=arr
    if not bydate: raise ValueError('No filenames matched YYYYMM_variable.tif or YYYY-MM_variable.tif.')
    frames=[]
    for date, layers in sorted(bydate.items()):
        ref=meta[date]; h,w=ref['shape']
        rows,cols=np.indices((h,w)); t=ref['transform']
        xs=t.c+(cols+0.5)*t.a+(rows+0.5)*t.b
        ys=t.f+(cols+0.5)*t.d+(rows+0.5)*t.e
        if str(ref['crs'])!='EPSG:4326':
            from rasterio.warp import transform as transform_coords
            xflat,yflat=transform_coords(ref['crs'],'EPSG:4326',xs.ravel().tolist(),ys.ravel().tolist())
            xs=np.asarray(xflat).reshape(h,w); ys=np.asarray(yflat).reshape(h,w)
        df=pd.DataFrame({'X':xs.ravel(),'Y':ys.ravel(),'date':date,'_pixel':np.arange(h*w)})
        for variable,arr in layers.items(): df[variable]=arr.ravel()
        frames.append(df)
    return pd.concat(frames,ignore_index=True),meta

class AdaptiveGWR(BaseEstimator, RegressorMixin):
    """Adaptive bi-square GWR, local weighted ridge-regularized linear fits.

    Input columns: selected environmental predictors followed by X, Y in degrees.
    Neighbors are selected in a locally projected kilometer approximation.
    This is NOT geographically weighted Random Forest.
    """
    def __init__(self, neighbors=50, ridge=0.01, chunk_size=512):
        self.neighbors=neighbors
        self.ridge=ridge
        self.chunk_size=chunk_size

    def _xy_km(self, xy):
        lat0=self.latitude_origin_
        return np.column_stack((xy[:,0]*111.32*np.cos(np.deg2rad(lat0)), xy[:,1]*110.57))

    def fit(self, X, y):
        arr=np.asarray(X,dtype=float)
        if arr.shape[1]<3: raise ValueError('GWR requires at least one predictor and X/Y coordinates.')
        self.latitude_origin_=float(np.median(arr[:,-1]))
        self.center_=arr[:,:-2].mean(axis=0)
        self.scale_=arr[:,:-2].std(axis=0)
        self.scale_[self.scale_<1e-12]=1.
        z=(arr[:,:-2]-self.center_)/self.scale_
        self.design_=np.column_stack((np.ones(len(arr)),z))
        self.response_=np.asarray(y,dtype=float)
        self.tree_=cKDTree(self._xy_km(arr[:,-2:]))
        self.n_neighbors_=min(max(int(self.neighbors),self.design_.shape[1]+3),len(arr))
        return self

    def predict(self, X):
        arr=np.asarray(X,dtype=float)
        z=(arr[:,:-2]-self.center_)/self.scale_
        design=np.column_stack((np.ones(len(arr)),z))
        out=np.empty(len(arr),dtype=float)
        for start in range(0,len(arr),int(self.chunk_size)):
            stop=min(start+int(self.chunk_size),len(arr))
            dist,idx=self.tree_.query(self._xy_km(arr[start:stop,-2:]),k=self.n_neighbors_)
            if dist.ndim==1: dist=dist[:,None]; idx=idx[:,None]
            for j in range(stop-start):
                d=dist[j]; inds=idx[j]
                bandwidth=max(float(d[-1]),1e-9)*1.000001
                w=np.maximum(0.,1.-(d/bandwidth)**2)**2
                a=self.design_[inds]; b=self.response_[inds]
                lhs=a.T@(w[:,None]*a)
                penalty=np.eye(lhs.shape[0])*float(self.ridge)
                penalty[0,0]=0.  # do not penalize intercept
                rhs=a.T@(w*b)
                try: beta=np.linalg.solve(lhs+penalty,rhs)
                except np.linalg.LinAlgError: beta=np.linalg.lstsq(lhs+penalty,rhs,rcond=None)[0]
                out[start+j]=design[start+j]@beta
        return out



class CompatibleCatBoost(BaseEstimator, RegressorMixin):
    """Sklearn-compatible adapter for CatBoost across sklearn releases."""
    def __init__(self, trees=150, depth=6, learning_rate=0.05, random_state=42, l2_leaf_reg=3.0):
        self.trees=trees; self.depth=depth; self.learning_rate=learning_rate; self.random_state=random_state; self.l2_leaf_reg=l2_leaf_reg
    def fit(self, X, y):
        from catboost import CatBoostRegressor
        self.estimator_=CatBoostRegressor(iterations=int(self.trees),depth=min(int(self.depth),10),learning_rate=float(self.learning_rate),l2_leaf_reg=float(self.l2_leaf_reg),verbose=False,thread_count=2,random_seed=int(self.random_state))
        self.estimator_.fit(X,y)
        self.feature_importances_=self.estimator_.feature_importances_
        return self
    def predict(self, X):
        return self.estimator_.predict(X)


class AdaptiveRFgwr(BaseEstimator, RegressorMixin):
    """Cloud-bounded geographically weighted RF approximation.

    Fits a global RF and local RFs centered at KMeans anchor points, using
    adaptive nearest-neighbor coarse training samples. Each prediction uses
    the nearest anchor's local forest and an optional global/local blend.
    This is NOT numerically identical to SpatialML::grf.
    The final two columns of X must be X,Y geographic coordinates.
    """
    def __init__(self, neighbors=50, anchors=24, trees=80, local_weight=0.7,
                 min_samples_leaf=2, random_state=42):
        self.neighbors=neighbors; self.anchors=anchors; self.trees=trees
        self.local_weight=local_weight; self.min_samples_leaf=min_samples_leaf
        self.random_state=random_state

    def fit(self, X, y):
        from sklearn.cluster import KMeans
        a=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float)
        if a.shape[1]<3: raise ValueError('RFgwr requires predictors plus X,Y.')
        if not 0<=self.local_weight<=1: raise ValueError('local_weight must be 0..1')
        self.global_=RandomForestRegressor(n_estimators=int(self.trees),min_samples_leaf=int(self.min_samples_leaf),n_jobs=2,random_state=self.random_state).fit(a[:,:-2],y)
        coords=a[:,-2:].copy(); coords[:,0]*=np.cos(np.deg2rad(np.mean(coords[:,1])))
        self.longitude_factor_=np.cos(np.deg2rad(np.mean(a[:,-1])))
        count=min(int(self.anchors),len(a)); k=min(max(10,int(self.neighbors)),len(a))
        self.anchor_coords_=KMeans(n_clusters=count,random_state=self.random_state,n_init=5).fit(coords).cluster_centers_
        nearest=cKDTree(coords)
        self.locals_=[]
        for j,center in enumerate(self.anchor_coords_):
            _,ix=nearest.query(center,k=k)
            model=RandomForestRegressor(n_estimators=int(self.trees),min_samples_leaf=int(self.min_samples_leaf),n_jobs=1,random_state=int(self.random_state)+j)
            model.fit(a[np.atleast_1d(ix),:-2],y[np.atleast_1d(ix)])
            self.locals_.append(model)
        self.anchor_tree_=cKDTree(self.anchor_coords_)
        self.feature_importances_=self.global_.feature_importances_
        return self

    def predict(self, X):
        a=np.asarray(X,dtype=float)
        global_pred=self.global_.predict(a[:,:-2])
        if self.local_weight==0: return global_pred
        coords=a[:,-2:].copy(); coords[:,0]*=self.longitude_factor_
        indices=self.anchor_tree_.query(coords)[1]
        local_pred=np.empty(len(a))
        for j in np.unique(indices):
            ix=np.flatnonzero(indices==j)
            local_pred[ix]=self.locals_[int(j)].predict(a[ix,:-2])
        return self.local_weight*local_pred+(1-self.local_weight)*global_pred


class AdaptiveGWGB(BaseEstimator, RegressorMixin):
    """Experimental anchor-based geographically weighted gradient boosting.

    Spatial anchor models are fitted using the k nearest coarse samples;
    predictions blend the closest local boosting model with a global model.
    This is an approximation, not a canonical published GWGB implementation.
    Last two input columns must be longitude X and latitude Y in degrees.
    """
    def __init__(self, neighbors=50, anchors=12, iterations=100, depth=4,
                 learning_rate=0.05, local_weight=0.7, random_state=42):
        self.neighbors=neighbors; self.anchors=anchors
        self.iterations=iterations; self.depth=depth
        self.learning_rate=learning_rate; self.local_weight=local_weight
        self.random_state=random_state

    def _new_estimator(self):
        return HistGradientBoostingRegressor(max_iter=int(self.iterations),
            max_depth=int(self.depth), learning_rate=float(self.learning_rate),
            min_samples_leaf=2, random_state=int(self.random_state))

    def fit(self, X, y):
        from sklearn.cluster import KMeans
        a=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float)
        if a.ndim!=2 or a.shape[1]<3: raise ValueError('GWGB requires predictors followed by X,Y coordinates.')
        if not 0 <= float(self.local_weight) <= 1: raise ValueError('GWGB local weight must be between 0 and 1.')
        if len(a)<20: raise ValueError('GWGB needs at least 20 coarse observations.')
        self.longitude_factor_=float(np.cos(np.deg2rad(np.mean(a[:,-1]))))
        coords=a[:,-2:].copy(); coords[:,0]*=self.longitude_factor_
        self.global_=self._new_estimator().fit(a[:,:-2],y)
        count=max(1,min(int(self.anchors),len(a)))
        k=min(len(a),max(20,int(self.neighbors)))
        self.anchor_coords_=KMeans(n_clusters=count,n_init=5,random_state=self.random_state).fit(coords).cluster_centers_
        tree=cKDTree(coords)
        self.locals_=[]
        for center in self.anchor_coords_:
            ix=np.atleast_1d(tree.query(center,k=k)[1])
            self.locals_.append(self._new_estimator().fit(a[ix,:-2],y[ix]))
        self.anchor_tree_=cKDTree(self.anchor_coords_)
        return self

    def predict(self, X):
        a=np.asarray(X,dtype=float)
        if a.ndim!=2 or a.shape[1]<3: raise ValueError('GWGB needs predictors and X,Y.')
        global_pred=self.global_.predict(a[:,:-2])
        if float(self.local_weight)==0: return global_pred
        coords=a[:,-2:].copy(); coords[:,0]*=self.longitude_factor_
        anchor_idx=self.anchor_tree_.query(coords)[1]
        local_pred=np.empty(len(a))
        for j in np.unique(anchor_idx):
            ix=np.flatnonzero(anchor_idx==j)
            local_pred[ix]=self.locals_[int(j)].predict(a[ix,:-2])
        return float(self.local_weight)*local_pred+(1-float(self.local_weight))*global_pred

def make_model(name, params, seed=42):
    """Create a model with explicit algorithm-specific hyperparameters.

    Default fallbacks preserve compatibility with earlier Geo-SMART calls.
    """
    t=int(params.get('trees',150)); depth=int(params.get('depth',6))
    leaf=int(params.get('leaf',2)); lr=float(params.get('learning_rate',0.05))
    mtry=params.get('max_features',1.0)
    if isinstance(mtry, str) and mtry.isdigit(): mtry=int(mtry)
    if name=='Random Forest':
        model=RandomForestRegressor(n_estimators=t,max_features=mtry,
            min_samples_leaf=leaf,min_samples_split=int(params.get('min_split',2)),
            max_depth=params.get('rf_depth',None),bootstrap=bool(params.get('bootstrap',True)),
            n_jobs=2,random_state=seed)
    elif name=='XGBoost':
        from xgboost import XGBRegressor
        model=XGBRegressor(n_estimators=t,max_depth=depth,learning_rate=lr,
            subsample=float(params.get('subsample',1.0)),
            colsample_bytree=float(params.get('colsample',1.0)),
            min_child_weight=float(params.get('min_child_weight',1.0)),
            reg_lambda=float(params.get('reg_lambda',1.0)),
            n_jobs=2,random_state=seed,tree_method='hist')
    elif name=='LightGBM':
        from lightgbm import LGBMRegressor
        model=LGBMRegressor(n_estimators=t,max_depth=depth,learning_rate=lr,
            num_leaves=int(params.get('num_leaves',31)),
            min_child_samples=int(params.get('min_child_samples',10)),
            colsample_bytree=float(params.get('colsample',1.0)),
            subsample=float(params.get('subsample',1.0)),subsample_freq=1,
            reg_lambda=float(params.get('reg_lambda',0.0)),
            verbosity=-1,n_jobs=2,random_state=seed)
    elif name=='GWR':
        model=AdaptiveGWR(neighbors=int(params.get('gwr_neighbors',50)),ridge=float(params.get('gwr_ridge',0.01)))
    elif name=='CART':
        model=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=leaf,
            min_samples_split=int(params.get('min_split',2)),
            max_features=mtry,ccp_alpha=float(params.get('ccp_alpha',0.0)),random_state=seed)
    elif name=='Extra Trees':
        model=ExtraTreesRegressor(n_estimators=t,max_features=mtry,
            min_samples_leaf=leaf,min_samples_split=int(params.get('min_split',2)),
            max_depth=params.get('rf_depth',None),n_jobs=2,random_state=seed)
    elif name=='CatBoost':
        model=CompatibleCatBoost(trees=t,depth=depth,learning_rate=lr,random_state=seed,
            l2_leaf_reg=float(params.get('l2_leaf_reg',3.0)))
    elif name=='Explainable Boosting Machine':
        from interpret.glassbox import ExplainableBoostingRegressor
        model=ExplainableBoostingRegressor(interactions=int(params.get('interactions',0)),
            max_rounds=t,learning_rate=lr,
            max_bins=int(params.get('max_bins',256)),
            n_jobs=2,random_state=seed)
    elif name=='RFgwr':
        model=AdaptiveRFgwr(neighbors=int(params.get('rfgwr_neighbors',50)),
            anchors=int(params.get('rfgwr_anchors',24)),trees=min(t,150),
            local_weight=float(params.get('rfgwr_local_weight',0.7)),
            min_samples_leaf=leaf,random_state=seed)
    elif name=='GWGB':
        model=AdaptiveGWGB(neighbors=int(params.get('gwgb_neighbors',50)),
            anchors=int(params.get('gwgb_anchors',12)),iterations=min(t,150),
            depth=depth,learning_rate=lr,
            local_weight=float(params.get('gwgb_local_weight',0.7)),random_state=seed)
    elif name=='NGBoost':
        try:
            from ngboost import NGBRegressor
            from ngboost.distns import Normal
            from sklearn.tree import DecisionTreeRegressor as BaseTree
        except ImportError as exc:
            raise ImportError('NGBoost is unavailable; check deployment logs.') from exc
        base=BaseTree(max_depth=int(params.get('ng_depth',3)),
            min_samples_leaf=int(params.get('leaf',2)),random_state=seed)
        model=NGBRegressor(Dist=Normal,Base=base,n_estimators=min(t,300),
            learning_rate=lr,minibatch_frac=float(params.get('minibatch_frac',1.0)),
            natural_gradient=bool(params.get('natural_gradient',True)),
            verbose=False,random_state=seed)
    elif name=='Hist Gradient Boosting':
        model=HistGradientBoostingRegressor(max_iter=t,max_depth=depth,
            max_leaf_nodes=int(params.get('max_leaf_nodes',31)),
            min_samples_leaf=int(params.get('min_child_samples',10)),
            l2_regularization=float(params.get('reg_lambda',0.0)),
            learning_rate=lr,random_state=seed)
    else: raise ValueError('Unsupported model')
    return make_pipeline(SimpleImputer(strategy='median',add_indicator=False),model)


def tune_hyperparameters(bundle,date,predictors,model_name,base_params,
                         validation='Spatial blocks',test_fraction=.2,seed=42,
                         candidates=None,max_trials=8):
    """Tune ONLY inside the outer training partition to protect the 20% test set.

    Each candidate is fitted on an inner subset of the 80% training data,
    then scored on an inner validation subset. Test observations are untouched.
    """
    from sklearn.model_selection import ParameterGrid
    coarse=bundle.coarse[bundle.coarse.date.astype(str)==date].copy()
    coarse[bundle.target]=pd.to_numeric(coarse[bundle.target],errors='coerce')
    coarse=coarse.replace([np.inf,-np.inf],np.nan).dropna(subset=[bundle.target,'X','Y'])
    for c in predictors: coarse[c]=pd.to_numeric(coarse[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    coarse=coarse.dropna(subset=predictors,how='all')
    if len(coarse)<30: raise ValueError('Need at least 30 valid coarse observations for tuning.')
    if validation=='Spatial blocks': outer_train,_=spatial_split(coarse,test_fraction,seed)
    else: outer_train,_=train_test_split(np.arange(len(coarse)),test_size=test_fraction,random_state=seed)
    inner=coarse.iloc[outer_train].reset_index(drop=True)
    try:
        if validation=='Spatial blocks': it,iv=spatial_split(inner,.25,seed+17)
        else: it,iv=train_test_split(np.arange(len(inner)),test_size=.25,random_state=seed+17)
    except ValueError:
        it,iv=train_test_split(np.arange(len(inner)),test_size=.25,random_state=seed+17)
    cols=list(predictors)+(['X','Y'] if model_name in ('GWR','RFgwr','GWGB') else [])
    x=inner[cols]; y=inner[bundle.target].to_numpy()
    if candidates is None: candidates={}
    options=list(ParameterGrid(candidates)) if candidates else [{}]
    if len(options)>max_trials:
        # Spread selected candidates across the deterministic Cartesian grid.
        chosen=np.unique(np.linspace(0,len(options)-1,int(max_trials),dtype=int))
        options=[options[int(i)] for i in chosen]
    rows=[]
    for idx,changes in enumerate(options,1):
        params=dict(base_params,**changes)
        try:
            fitted=make_model(model_name,params,seed)
            fitted.fit(x.iloc[it],y[it])
            pred=fitted.predict(x.iloc[iv]); sc=metrics(y[iv],pred)
            rows.append({'Trial':idx,**changes,'R²':sc['R²'],'RMSE':sc['RMSE'],
                         'MAE':sc['MAE'],'Bias':sc['Bias'],'Status':'OK'})
        except Exception as exc:
            rows.append({'Trial':idx,**changes,'R²':np.nan,'RMSE':np.nan,
                         'MAE':np.nan,'Bias':np.nan,'Status':str(exc)[:120]})
    table=pd.DataFrame(rows)
    valid=table[table.Status=='OK'].sort_values('RMSE')
    if valid.empty: raise ValueError('All tuning trials failed: '+str(table.Status.iloc[0]))
    best={k:valid.iloc[0][k].item() if hasattr(valid.iloc[0][k],'item') else valid.iloc[0][k]
          for k in candidates}
    return {'trials':table,'best_params':best,'best_rmse':float(valid.iloc[0]['RMSE']),
            'inner_train_n':len(it),'inner_validation_n':len(iv),
            'outer_train_n':len(outer_train), 'validation':validation}

def spatial_split(df, test_fraction, seed, blocks=5):
    # Group spatially by quantized coordinates, preventing same block in train and test.
    x=df['X'].to_numpy(); y=df['Y'].to_numpy()
    gx=np.floor((x-x.min())/(np.ptp(x)+1e-12)*blocks).clip(0,blocks-1).astype(int)
    gy=np.floor((y-y.min())/(np.ptp(y)+1e-12)*blocks).clip(0,blocks-1).astype(int)
    groups=gx+blocks*gy
    if np.unique(groups).size<3: raise ValueError('Insufficient independent spatial blocks. Use random validation or larger region.')
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=test_fraction,random_state=seed).split(df,groups=groups))
    return tr,te

def metrics(y, p):
    return {'R²':float(r2_score(y,p)) if len(y)>1 else np.nan,'RMSE':float(np.sqrt(mean_squared_error(y,p))), 'MAE':float(mean_absolute_error(y,p)), 'Bias':float(np.mean(p-y)), 'N':len(y)}

def train_and_predict(bundle,date,predictors,model_name,params,validation='Spatial blocks',test_fraction=.2,seed=42,correction='Nearest',max_train=100_000):
    coarse=bundle.coarse[bundle.coarse.date.astype(str)==date].copy()
    fine=bundle.fine[bundle.fine.date.astype(str)==date].copy()
    coarse[bundle.target]=pd.to_numeric(coarse[bundle.target],errors='coerce')
    coarse=coarse.replace([np.inf,-np.inf],np.nan).dropna(subset=[bundle.target,'X','Y'])
    for c in predictors:
        coarse[c]=pd.to_numeric(coarse[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
        fine[c]=pd.to_numeric(fine[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
    coarse=coarse.dropna(subset=predictors,how='all')
    fine=fine.dropna(subset=['X','Y']).dropna(subset=predictors,how='all')
    if len(coarse)<20: raise ValueError('At least 20 valid coarse samples are required for training and evaluation.')
    if len(coarse)>max_train: coarse=coarse.sample(max_train,random_state=seed).copy()
    if len(fine)==0: raise ValueError('No valid fine-grid predictor rows.')
    if validation=='Spatial blocks': tr,te=spatial_split(coarse,test_fraction,seed)
    else: tr,te=train_test_split(np.arange(len(coarse)),test_size=test_fraction,random_state=seed)
    if len(te)<2: raise ValueError('Insufficient held-out samples.')
    model_columns=predictors+['X','Y'] if model_name in ('GWR','RFgwr','GWGB') else predictors
    x=coarse[model_columns]; y=coarse[bundle.target].to_numpy()
    pipeline=make_model(model_name,params,seed)
    pipeline.fit(x.iloc[tr],y[tr])
    train_pred=pipeline.predict(x.iloc[tr])
    held=pipeline.predict(x.iloc[te])
    training_score=metrics(y[tr],train_pred)
    score=metrics(y[te],held)
    training=pd.DataFrame({'X':coarse.iloc[tr]['X'].to_numpy(),'Y':coarse.iloc[tr]['Y'].to_numpy(),'observed':y[tr],'predicted':train_pred})
    test=pd.DataFrame({'X':coarse.iloc[te]['X'].to_numpy(),'Y':coarse.iloc[te]['Y'].to_numpy(),'observed':y[te],'predicted':held})
    # Fit final model on all available coarse observations after evaluation.
    final=clone(pipeline).fit(x,y)
    coarse['predicted']=final.predict(x)
    overall_score=metrics(y,coarse['predicted'].to_numpy())
    overall=pd.DataFrame({'X':coarse['X'].to_numpy(),'Y':coarse['Y'].to_numpy(),'observed':y,'predicted':coarse['predicted'].to_numpy()})
    coarse['residual']=coarse[bundle.target]-coarse['predicted']
    fine['predicted']=final.predict(fine[model_columns])
    if correction=='None': fine['residual_interp']=0.
    else:
        xy=coarse[['X','Y']].to_numpy(); dest=fine[['X','Y']].to_numpy()
        if correction=='Linear':
            try:
                interp=griddata(xy,coarse['residual'].to_numpy(),dest,method='linear')
                near=griddata(xy,coarse['residual'].to_numpy(),dest,method='nearest')
                fine['residual_interp']=np.where(np.isfinite(interp),interp,near)
            except Exception: fine['residual_interp']=griddata(xy,coarse['residual'].to_numpy(),dest,method='nearest')
        else: fine['residual_interp']=coarse['residual'].to_numpy()[cKDTree(xy).query(dest)[1]]
    fine['downscaled']=fine['predicted']+fine['residual_interp']
    return {'coarse':coarse,'fine':fine,'training':training,'heldout':test,'overall':overall,'metrics':score,'stage_metrics':{'Training (80%)':training_score,'Testing (20%)':score,'Overall (100%)':overall_score},'validation':validation,'test_fraction':test_fraction,'model':final,'predictors':predictors,'date':date,'model_name':model_name,'correction':correction}

def rasterize_table(df,column,template=None,max_pixels=2_000_000):
    """Create GeoTIFF from XY points. Use exact original raster grid when available."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin
    if template:
        shape=template['shape']; transform=template['transform']; crs=template['crs']
        if shape[0]*shape[1]>max_pixels: raise ValueError('Raster too large for export.')
        if '_pixel' in df.columns:
            a=np.full(shape[0]*shape[1],np.nan,dtype='float32')
            idx=df['_pixel'].to_numpy(dtype=int); ok=(idx>=0)&(idx<len(a)); a[idx[ok]]=df[column].to_numpy(dtype='float32')[ok]
            arr=a.reshape(shape)
        else:
            raise ValueError('Original grid metadata requires pixel indices.')
    else:
        xs=np.sort(df['X'].dropna().unique()); ys=np.sort(df['Y'].dropna().unique())
        if len(xs)<2 or len(ys)<2: raise ValueError('Cannot infer raster resolution from fewer than two unique X/Y coordinates.')
        dx=float(np.median(np.diff(xs))); dy=float(np.median(np.diff(ys)))
        if dx<=0 or dy<=0: raise ValueError('Invalid coordinate spacing.')
        width=int(round((xs[-1]-xs[0])/dx))+1; height=int(round((ys[-1]-ys[0])/dy))+1
        if width*height>max_pixels: raise ValueError('Irregular/sparse CSV points would create an excessively large raster. Export CSV or supply GeoTIFF inputs.')
        transform=from_origin(xs[0]-dx/2,ys[-1]+dy/2,dx,dy); crs='EPSG:4326'
        arr=np.full((height,width),np.nan,dtype='float32')
        cc=np.rint((df['X'].to_numpy()-xs[0])/dx).astype(int)
        rr=np.rint((ys[-1]-df['Y'].to_numpy())/dy).astype(int)
        ok=(rr>=0)&(rr<height)&(cc>=0)&(cc<width)
        arr[rr[ok],cc[ok]]=df[column].to_numpy(dtype='float32')[ok]
    with MemoryFile() as mem:
        with mem.open(driver='GTiff',height=arr.shape[0],width=arr.shape[1],count=1,dtype='float32',crs=crs,transform=transform,compress='deflate',nodata=-9999.) as ds:
            ds.write(np.where(np.isfinite(arr),arr,-9999.).astype('float32'),1)
        return mem.read()
