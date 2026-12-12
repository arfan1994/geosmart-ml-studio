"""Geo-SMART: GRACE downscaling, spatial raster maps and ML optimization."""
import io, json, os, base64
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from core.engine import (from_csv, read_raster_zip, validate_bundle,
    train_and_predict, rasterize_table, tune_hyperparameters, make_model)

st.set_page_config(page_title='Geo-SMART ML+',page_icon='🌍',layout='wide',initial_sidebar_state='expanded')
st.markdown("""<style>
.stApp{background:#f5f8fc} [data-testid="stSidebar"]{background:#edf3fa;border-right:1px solid #dce7f3}
.block-container{padding-top:1.6rem;max-width:1450px}
.hero{background:linear-gradient(112deg,#183e73 0%,#28518c 62%,#347da3 100%);color:white;padding:28px 32px;border-radius:16px;margin-bottom:22px;box-shadow:0 10px 25px rgba(23,55,94,.12);display:flex;align-items:center;gap:28px}
.hero h1{font-size:2.3rem;margin:0;color:white;font-weight:800;letter-spacing:-.03em}.hero p{margin:7px 0 0;color:#eaf4ff;font-size:1rem;line-height:1.55}
.hero-logo{width:178px;min-width:178px;background:white;border-radius:12px;padding:11px;box-shadow:0 4px 12px #17375e22}
div.stButton>button[kind="primary"]{background:#28518C;color:white;border-radius:8px}
[data-testid="stMetric"]{background:white;border:1px solid #dce5f0;padding:14px;border-radius:11px;box-shadow:0 2px 10px #17375e08}
[data-testid="stSidebar"] [data-testid="stImage"]{display:none}
.welcome-card{background:white;border:1px solid #dce7f3;border-radius:14px;padding:19px 20px;min-height:125px;box-shadow:0 3px 14px #17375e09}
.welcome-card strong{color:#204e87;font-size:1.05rem}.welcome-card p{color:#5d7089;font-size:.92rem;margin:10px 0 0}
.section-kicker{color:#3d6b9b;font-size:.83rem;font-weight:700;letter-spacing:.09em;text-transform:uppercase}
</style>""",unsafe_allow_html=True)
logo=Path(__file__).parent/'assets'/'geosmart_logo.png'
if 'bundle' not in st.session_state: st.session_state.bundle=None
if 'result' not in st.session_state: st.session_state.result=None
if 'job_key' not in st.session_state: st.session_state.job_key=None
if 'tuning' not in st.session_state: st.session_state.tuning=None

with st.sidebar:
    st.markdown('### Geo-SMART ML+')
    st.caption('Water assessment · ML downscaling')
    page=st.radio('Navigation',['Data Manager','Model Training','Map Analyzer','Statistical Analyzer','Download','About Tool'],label_visibility='collapsed')
    st.divider()
    st.caption('Model training is started manually. Changing maps or charts never retrains a model.')
    if st.session_state.bundle:
        b=st.session_state.bundle
        st.success(f'{len(b.dates)} common period(s) · {len(b.predictors)} predictor(s)')
    if st.session_state.result: st.info('Latest trained results available')

logo_html = ('<img class="hero-logo" src="data:image/png;base64,'+base64.b64encode(logo.read_bytes()).decode('ascii')+'" alt="Geo-SMART logo">') if logo.exists() else ''
st.markdown('<div class="hero">'+logo_html+'<div><h1>Geo-SMART ML+</h1><p>Advanced AI/ML Extension for Spatial Downscaling and Water Resources Assessment</p></div></div>',unsafe_allow_html=True)

def ready():
    if st.session_state.bundle is None:
        st.warning('Import coarse and fine data in Data Manager first.'); return False
    return True

def result_ready():
    if st.session_state.result is None:
        st.warning('Train a model under Model Training first.'); return False
    return True

def csv_bytes(df): return df.to_csv(index=False).encode('utf-8')

def raster_map(df,col,title,template=None):
    """Raster tiles, NOT point markers. Original raster geometry retained."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    from rasterio.transform import array_bounds
    from PIL import Image
    import folium
    import streamlit.components.v1 as components
    try:
        tif=rasterize_table(df,col,template)
        with MemoryFile(tif) as mem, mem.open() as src:
            source=src.read(1,masked=True).filled(np.nan).astype('float32')
            source[source==-9999]=np.nan
            # Use a manageable display grid while preserving raster-cell areas.
            bounds=src.bounds
            if src.crs is None: raise ValueError('Missing raster CRS')
            if str(src.crs)=='EPSG:4326' and source.size<=400_000:
                arr=source; transform=src.transform
            else:
                dst_transform,width,height=calculate_default_transform(src.crs,'EPSG:4326',src.width,src.height,*bounds)
                native_width,native_height=width,height
                scale=min(1.,600/max(width,height))
                width=max(1,int(width*scale));height=max(1,int(height*scale))
                from affine import Affine
                transform=dst_transform*Affine.scale(native_width/width,native_height/height)
                arr=np.full((height,width),np.nan,dtype='float32')
                reproject(source,arr,src_transform=src.transform,src_crs=src.crs,
                          src_nodata=np.nan,dst_transform=transform,dst_crs='EPSG:4326',
                          dst_nodata=np.nan,resampling=Resampling.nearest)
            west,south,east,north=array_bounds(arr.shape[0],arr.shape[1],transform)
        good=arr[np.isfinite(arr)]
        if not good.size: st.warning(f'{title}: no valid raster pixels');return
        vmin=float(np.nanpercentile(good,2));vmax=float(np.nanpercentile(good,98))
        if vmax<=vmin: vmax=vmin+1.
        colors=np.array([[49,54,149],[116,173,209],[255,255,255],[244,165,130],[165,0,38]],dtype=float)
        u=np.clip((arr-vmin)/(vmax-vmin),0,1)
        q=u*4; i=np.minimum(np.floor(np.nan_to_num(q)).astype(int),3); frac=np.nan_to_num(q)-i
        rgb=colors[i]*(1-frac[...,None])+colors[i+1]*frac[...,None]
        alpha=np.where(np.isfinite(arr),215,0).astype('uint8')
        rgba=np.dstack([rgb.astype('uint8'),alpha])
        png=Image.fromarray(rgba,'RGBA')
        png_buffer=io.BytesIO()
        png.save(png_buffer,format='PNG')
        png_url='data:image/png;base64,'+base64.b64encode(png_buffer.getvalue()).decode('ascii')
        mp=folium.Map(location=[(south+north)/2,(west+east)/2],zoom_start=5,tiles='OpenStreetMap',control_scale=True)
        folium.raster_layers.ImageOverlay(image=png_url,bounds=[[south,west],[north,east]],opacity=0.92,interactive=False,name=title).add_to(mp)
        mp.fit_bounds([[south,west],[north,east]])
        st.markdown(f'**{title}**')
        components.html(mp.get_root().render(),height=370,scrolling=False)
        st.caption(f'Raster grid · {col} (mm) · display range {vmin:,.1f} to {vmax:,.1f}; transparent pixels are NoData')
        st.markdown('<div style="height:9px;border-radius:3px;background:linear-gradient(90deg,#313695,#74add1,#ffffff,#f4a582,#a50026)"></div>',unsafe_allow_html=True)
        st.caption(f'{vmin:,.1f} mm ← lower values · higher values → {vmax:,.1f} mm')
    except Exception as exc: st.error(f'Unable to render raster {title}: {exc}')

# Pair slider and numeric input; both update the same underlying value.
def paired(label,key,lo,hi,default,step=1,integer=True):
    state=st.session_state
    if key not in state: state[key]=default
    if key+'_slider' not in state: state[key+'_slider']=state[key]
    if key+'_number' not in state: state[key+'_number']=state[key]
    def from_slider():
        state[key]=state[key+'_slider']; state[key+'_number']=state[key]
    def from_number():
        state[key]=state[key+'_number']; state[key+'_slider']=state[key]
    a,b=st.columns([3,1])
    with a:
        st.slider(label,min_value=lo,max_value=hi,step=step,
                  key=key+'_slider',on_change=from_slider)
    with b:
        st.number_input('Value',min_value=lo,max_value=hi,step=step,
                        key=key+'_number',on_change=from_number,label_visibility='collapsed')
    return state[key]

def parameter_ui(model,pcount):
    """Only controls relevant to the chosen model are rendered."""
    params={'trees':150,'depth':6,'leaf':2,'learning_rate':.05}
    def P(label,key,lo,hi,default,step=1):
        return paired(label,f'param_{model}_{key}',lo,hi,default,step)
    tree_models=['Random Forest','Extra Trees','XGBoost','LightGBM','CatBoost','Hist Gradient Boosting','RFgwr','GWGB','NGBoost','Explainable Boosting Machine']
    if model in tree_models: params['trees']=P('Number of trees / boosting iterations (n_estimators)', 'trees',25,500,150,25)
    if model in ['Random Forest','Extra Trees','CART','RFgwr','NGBoost']:
        params['leaf']=P('Minimum samples per leaf (nodesize)', 'leaf',1,20,2)
    if model in ['Random Forest','Extra Trees','CART']:
        params['min_split']=P('Minimum samples to split', 'min_split',2,30,2)
        mtry_options=['All features','Square root','One third','Half']
        mtry=st.selectbox('Predictors per split (mtry)',mtry_options,key='mtry_'+model)
        params['max_features']={'All features':1.0,'Square root':'sqrt','One third':max(1,pcount//3),'Half':max(1,pcount//2)}[mtry]
    if model in ['Random Forest','Extra Trees']:
        depth=st.number_input('Maximum tree depth (0 = unlimited)',min_value=0,max_value=60,value=0,key='rfdepth_'+model)
        params['rf_depth']=int(depth) or None
    if model=='Random Forest': params['bootstrap']=st.checkbox('Bootstrap sampling',value=True,key='bootstrap_rf')
    if model in ['CART','XGBoost','LightGBM','CatBoost','Hist Gradient Boosting','GWGB']:
        params['depth']=P('Maximum tree depth', 'depth',2,16,6)
    if model in ['XGBoost','LightGBM','CatBoost','Hist Gradient Boosting','GWGB','NGBoost','Explainable Boosting Machine']:
        params['learning_rate']=P('Learning rate', 'learning_rate',.005,.30,.05,.005)
    if model in ['XGBoost','LightGBM']:
        params['subsample']=P('Row subsampling fraction','subsample',.5,1.0,1.0,.05)
        params['colsample']=P('Column subsampling fraction','colsample',.5,1.0,1.0,.05)
        params['reg_lambda']=P('L2 regularization','reg_lambda',0.,10.,1.,.25)
    if model=='XGBoost': params['min_child_weight']=P('Minimum child weight','min_child_weight',1.,20.,1.,1.)
    if model=='LightGBM':
        params['num_leaves']=P('Number of leaves','num_leaves',2,128,31)
        params['min_child_samples']=P('Minimum samples per leaf','min_child_samples',2,50,10)
    if model=='CatBoost': params['l2_leaf_reg']=P('L2 leaf regularization','l2_leaf_reg',1.,20.,3.,1.)
    if model=='CART': params['ccp_alpha']=P('Pruning complexity (ccp_alpha)','ccp_alpha',0.,.10,0.,.005)
    if model=='Hist Gradient Boosting':
        params['max_leaf_nodes']=P('Maximum leaf nodes','max_leaf_nodes',2,100,31)
        params['min_child_samples']=P('Minimum samples per leaf','min_child_samples',2,50,10)
        params['reg_lambda']=P('L2 regularization','reg_lambda',0.,10.,0.,.25)
    if model=='GWR':
        params['gwr_neighbors']=P('Adaptive nearest neighbors (bandwidth)','gwr_neighbors',15,200,50,5)
        params['gwr_ridge']=P('Ridge stabilization','gwr_ridge',.0001,1.,.01,.0001)
    if model=='RFgwr':
        st.caption('Experimental anchor-based spatial Random Forest; not identical to R SpatialML::grf.')
        params['rfgwr_neighbors']=P('Nearest coarse observations','rfgwr_neighbors',20,150,50,5)
        params['rfgwr_anchors']=P('Spatial model anchors','rfgwr_anchors',4,48,24,2)
        params['rfgwr_local_weight']=P('Local RF prediction weight','rfgwr_local_weight',0.,1.,.7,.05)
    if model=='GWGB':
        st.caption('Experimental spatial-anchor boosting, blended with a global model.')
        params['gwgb_neighbors']=P('Nearest coarse observations','gwgb_neighbors',20,150,50,5)
        params['gwgb_anchors']=P('Spatial boosting anchors','gwgb_anchors',4,32,12,2)
        params['gwgb_local_weight']=P('Local boosting prediction weight','gwgb_local_weight',0.,1.,.7,.05)
    if model=='NGBoost':
        params['ng_depth']=P('Base learner depth','ng_depth',1,8,3)
        params['minibatch_frac']=P('Minibatch fraction','minibatch_frac',.5,1.,1.,.05)
        params['natural_gradient']=st.checkbox('Use natural gradient',value=True,key='ng_natural')
    if model=='Explainable Boosting Machine':
        params['interactions']=P('Pairwise interaction terms','interactions',0,10,0)
        params['max_bins']=P('Maximum bins','max_bins',16,256,128,16)
    return params

def candidate_grid(model, params, points=15, tree_max=500):
    """Dense, reproducible parameter grids; full curves require evaluating all combinations."""
    points = int(points)
    def integers(low, high, n=points):
        return sorted(set(int(round(v)) for v in np.linspace(low, high, n)))
    def floats(low, high, n=points):
        return sorted(set(round(float(v), 5) for v in np.linspace(low, high, n)))
    if model in ('Random Forest', 'Extra Trees'):
        count=int(params.get('feature_count',7))
        return {'trees': integers(25, tree_max),
                'leaf': [1,2,4],
                'max_features': sorted(set([1,max(1,int(round(count**.5))),count]))}
    if model in ('XGBoost','LightGBM','CatBoost','Hist Gradient Boosting','GWGB'):
        return {'trees': integers(25,tree_max), 'depth':[3,6,9],
                'learning_rate':[.025,.05,.1]}
    if model=='CART': return {'depth':integers(2,16),'leaf':[1,2,4]}
    if model=='GWR': return {'gwr_neighbors':integers(15,200),'gwr_ridge':[.001,.01,.1]}
    if model=='RFgwr': return {'rfgwr_neighbors':integers(20,150),'rfgwr_local_weight':[.3,.6,.9]}
    if model=='NGBoost': return {'trees':integers(25,tree_max),'learning_rate':[.025,.05,.1]}
    if model=='Explainable Boosting Machine': return {'trees':integers(25,tree_max),'learning_rate':[.025,.05,.1]}
    return {'trees':integers(25,tree_max)}


def tuning_panel(tune):
    st.markdown('### Hyperparameter optimization — systematic grid search')
    st.caption('All candidate combinations use the same inner-validation split within the outer training data. The outer 20% test set is excluded from tuning.')
    trials=tune['trials'].copy()
    good=trials.loc[trials.Status.eq('OK')].copy()
    if good.empty:
        st.warning('No successful parameter combinations.')
        return
    best_row=good.loc[good['RMSE'].idxmin()]
    a,b,c=st.columns(3)
    a.metric('Best validation RMSE',f"{best_row['RMSE']:.3f} mm")
    b.metric('Best validation R²',f"{best_row['R²']:.3f}")
    c.metric('Evaluated combinations',f"{len(good)} / {len(trials)}")
    param_names=list(tune['best_params'])
    st.markdown('#### Best parameter combination (minimum validation RMSE)')
    best_table=pd.DataFrame([{'Parameter':k,'Optimal value':best_row[k]} for k in param_names])
    st.dataframe(best_table,hide_index=True,use_container_width=True)
    st.markdown('#### All combinations, ranked by validation RMSE')
    ordered=trials.sort_values('RMSE',na_position='last').reset_index(drop=True)
    ordered.insert(0,'Rank',range(1,len(ordered)+1))
    st.dataframe(ordered,use_container_width=True,hide_index=True)
    st.download_button('Download complete tuning results (CSV)',csv_bytes(ordered),'geosmart_hyperparameter_grid.csv','text/csv')
    st.markdown('#### Hyperparameter response curves')
    st.caption('One primary X-axis per model; each line compares a secondary parameter. Other parameters are fixed at the best validation setting. Reverse-axis plots are intentionally omitted.')
    # Avoid duplicate reverse plots (e.g., ridge vs neighbors after neighbors vs ridge).
    # Keep the first model-specific grid parameter as the sole primary axis.
    x_name=param_names[0]
    group_names=[k for k in param_names if k!=x_name]
    if not group_names:
        fig=px.line(good.sort_values(x_name),x=x_name,y='RMSE',markers=True,
                    title=f'{x_name} vs validation RMSE',hover_data=['R²','MAE','Bias','Trial'])
        fig.update_layout(height=450,margin=dict(l=20,r=20,t=60,b=30))
        st.plotly_chart(fig,use_container_width=True)
    else:
        for group_name in group_names:
            subset=good.copy()
            for k in param_names:
                if k not in (x_name,group_name):
                    subset=subset.loc[subset[k].eq(best_row[k])]
            if subset.empty or subset[x_name].nunique()<2: continue
            subset=subset.sort_values(x_name)
            subset[group_name]=subset[group_name].map(lambda v: f'{v:g}' if isinstance(v,(int,float,np.integer,np.floating)) else str(v))
            fig=px.line(subset,x=x_name,y='RMSE',color=group_name,markers=True,
                        title=f'{x_name} vs validation RMSE · grouped by {group_name}',
                        hover_data=['R²','MAE','Bias','Trial'],
                        labels={'RMSE':'Validation RMSE (mm)',x_name:x_name})
            fig.update_layout(legend_title_text=group_name,height=450,
                              margin=dict(l=20,r=25,t=65,b=35),
                              plot_bgcolor='white',paper_bgcolor='white',
                              font=dict(color='#23436b'))
            fig.update_yaxes(autorange=True,showgrid=True,gridcolor='#e8eef5')
            fig.update_xaxes(showgrid=True,gridcolor='#f0f3f8')
            st.plotly_chart(fig,use_container_width=True)

def performance_panel(res):
    """Three distinct fits/evaluations: 80% training, 20% held-out, 100% refit."""
    st.markdown('### Model performance at three stages')
    st.caption('Training and testing use the SAME 80%-fit model. Overall uses a NEW model refitted on 100% of coarse observations. The overall score is in-sample, not an independent validation score. Percentages are approximate under spatial-block validation.')
    stages=[('Training (80%)','training'),('Testing (20%)','heldout'),('Overall (100%)','overall')]
    metric_rows=[]
    for stage,key in stages:
        m=res['stage_metrics'][stage]
        metric_rows.append({'Stage':stage,'R²':m['R²'],'RMSE':m['RMSE'],'MAE':m['MAE'],'Bias':m['Bias'],'N':m['N']})
    summary=pd.DataFrame(metric_rows).set_index('Stage')
    st.dataframe(summary.style.format({'R²':'{:.3f}','RMSE':'{:.3f}','MAE':'{:.3f}','Bias':'{:.3f}'}),use_container_width=True)
    st.download_button('Download three-stage metrics (CSV)',csv_bytes(summary.reset_index()),f"three_stage_metrics_{res['date']}.csv",'text/csv',key='three_stage_metrics')
    for stage,key in stages:
        data=res[key].copy()
        m=res['stage_metrics'][stage]
        st.markdown(f'#### {stage} — {m["N"]:,} coarse observations')
        cols=st.columns(5)
        for col,name in zip(cols,['R²','RMSE','MAE','Bias','N']):
            value=m[name]
            col.metric(name,f'{value:,}' if name=='N' else f'{value:.3f}')
        left,right=st.columns(2)
        with left:
            fig=px.scatter(data,x='observed',y='predicted',opacity=.65,title=f'{stage}: observed vs predicted GRACE',labels={'observed':'Observed GRACE (mm)','predicted':'Predicted GRACE (mm)'})
            lo=float(np.nanmin(data[['observed','predicted']].to_numpy()))
            hi=float(np.nanmax(data[['observed','predicted']].to_numpy()))
            if hi<=lo: hi=lo+1
            fig.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],mode='lines',name='1:1 line',line=dict(dash='dash',color='black')))
            fig.update_xaxes(range=[lo,hi]);fig.update_yaxes(range=[lo,hi],scaleanchor='x',scaleratio=1)
            st.plotly_chart(fig,use_container_width=True)
        with right:
            data['error']=data['predicted']-data['observed']
            fig=px.histogram(data,x='error',nbins=30,title=f'{stage}: prediction errors',labels={'error':'Predicted − observed GRACE (mm)'})
            fig.add_vline(x=0,line_dash='dash',line_color='black')
            st.plotly_chart(fig,use_container_width=True)
        st.download_button(f'Download {stage} predictions (CSV)',csv_bytes(data),f"{key}_predictions_{res['date']}.csv",'text/csv',key=f'pred_{key}')


if page=='Data Manager':
    st.markdown('<div class="section-kicker">Explore · Train · Map · Download</div>',unsafe_allow_html=True)
    st.markdown('## Satellite observations to decision-ready water maps')
    st.write('Upload Geo-SMART exports, compare spatial AI models, inspect three-stage validation, and produce georeferenced downscaled GRACE rasters — entirely in your browser.')
    wc1,wc2,wc3=st.columns(3)
    with wc1: st.markdown('<div class="welcome-card"><strong>01 · Prepare data</strong><p>Import monthly coarse and fine GeoTIFF ZIPs or CSV tables with automatic predictor matching.</p></div>',unsafe_allow_html=True)
    with wc2: st.markdown('<div class="welcome-card"><strong>02 · Optimize models</strong><p>Compare ML and geographically weighted models with systematic RMSE tuning curves.</p></div>',unsafe_allow_html=True)
    with wc3: st.markdown('<div class="welcome-card"><strong>03 · Map & export</strong><p>Explore four aligned raster maps and export corrected fine-resolution GRACE products.</p></div>',unsafe_allow_html=True)
    st.divider()
    st.subheader('1 · Import Geo-SMART datasets')
    st.info('Import matching coarse/fine CSV tables, or ZIP archives of YYYYMM_variable.tif rasters. The fine data must contain the same predictor names as coarse data; the target (GRACE) belongs only in coarse data.')
    mode=st.radio('Data format',['CSV tables','GeoTIFF ZIP archives'],horizontal=True)
    a,b=st.columns(2)
    with a: coarse=st.file_uploader('Coarse-resolution data',type=['csv'] if mode=='CSV tables' else ['zip'],key='coarse_up')
    with b: fine=st.file_uploader('Fine-resolution data',type=['csv'] if mode=='CSV tables' else ['zip'],key='fine_up')
    target=st.text_input('Response column (leave empty for automatic detection)',value='',help='Common names: lwe_thickness, TWSA, GWSA')
    if st.button('Import and validate',type='primary',disabled=not (coarse and fine)):
        try:
            with st.spinner('Reading and validating datasets...'):
                if mode=='CSV tables': bundle=from_csv(coarse,fine,target.strip() or None)
                else:
                    c,cm=read_raster_zip(coarse); f,fm=read_raster_zip(fine)
                    bundle=validate_bundle(c,f,target.strip() or None,raster_meta={'coarse':cm,'fine':fm})
                st.session_state.bundle=bundle; st.session_state.result=None; st.session_state.job_key=None; st.session_state.tuning=None
            st.success('Data imported successfully.')
        except Exception as exc: st.error(f'Import failed: {exc}')
    if ready():
        b=st.session_state.bundle
        x,y,z=st.columns(3)
        x.metric('Coarse observations',f'{len(b.coarse):,}'); y.metric('Fine pixels',f'{len(b.fine):,}'); z.metric('Matching dates',len(b.dates))
        st.write('**Available periods:**',', '.join(b.dates[:40])+(' …' if len(b.dates)>40 else ''))
        st.write('**Matching predictors:**', ', '.join(b.predictors))
        for w in b.warnings: st.warning(w)
        with st.expander('Preview imported tables'):
            st.write('Coarse'); st.dataframe(b.coarse.head(10)); st.write('Fine'); st.dataframe(b.fine.head(10))


elif page=='Model Training':
    st.subheader('2 · Model training and GRACE downscaling')
    if ready():
        b=st.session_state.bundle
        left,right=st.columns([1,1])
        with left:
            date=st.selectbox('Observation period',b.dates)
            model=st.selectbox('ML algorithm',['Random Forest','XGBoost','LightGBM','CatBoost','Extra Trees','CART','Hist Gradient Boosting','GWR','RFgwr','Explainable Boosting Machine','GWGB','NGBoost'])
            predictors=st.multiselect('Environmental predictors',b.predictors,default=b.predictors)
            validation=st.selectbox('Validation design',['Spatial blocks','Random 80/20'])
            test_fraction=paired('Test fraction','test_fraction',.1,.4,.2,.05)
            correction=st.selectbox('Residual correction',['Nearest','Linear','None'])
            seed=st.number_input('Random seed',0,999999,42)
        with right:
            st.markdown('### Model-specific hyperparameters')
            params=parameter_ui(model,len(predictors))
        st.markdown('### Hyperparameter search')
        st.caption('Evaluate parameter combinations on a systematic grid within the training partition. The outer test partition is reserved for final evaluation.')
        c1,c2=st.columns(2)
        with c1:
            grid_points=st.number_input('Values along primary parameter axis',min_value=3,max_value=30,value=15,step=1,
                                        help='15 points produces smoother GEE-style tuning curves.')
        with c2:
            tree_ceiling=st.number_input('Maximum trees / boosting iterations',min_value=100,max_value=1000,value=500,step=25,
                                         help='The primary tree axis extends to this value.')
        grid=candidate_grid(model,dict(params,feature_count=len(predictors)),int(grid_points),int(tree_ceiling))
        sizes={k:len(v) for k,v in grid.items()}
        total=int(np.prod(list(sizes.values())))
        st.caption('Grid: '+', '.join(f'{k} ({n} values)' for k,n in sizes.items()))
        st.info(f'{total} combinations in full grid. For complete continuous curves, evaluate all combinations. Large grids may exceed Community Cloud time or memory limits.')
        max_combinations=st.number_input('Maximum combinations to evaluate',min_value=2,max_value=max(2,total),value=total,step=1)
        if total>max_combinations:
            st.warning('Only a subset will be evaluated; response curves may be incomplete. Increase the limit to the full grid count for complete curves.')
        if st.button('Run hyperparameter search',disabled=not predictors):
            try:
                with st.spinner('Evaluating candidate settings on inner validation...'):
                    tune=tune_hyperparameters(b,date,predictors,model,params,validation,test_fraction,int(seed),grid,int(max_combinations))
                st.session_state.tuning={'result':tune,'model':model,'date':date,'predictors':tuple(predictors)}
                st.success('Hyperparameter search completed. Review plots in Statistical Analyzer.')
            except Exception as exc: st.error(f'Tuning failed: {exc}')
        active=st.session_state.tuning
        if active and active['model']==model and active['date']==date and active['predictors']==tuple(predictors):
            st.info('Tuning results available in Statistical Analyzer.')
            st.write('**Suggested best parameters:**',active['result']['best_params'])
            if st.button('Train using best tuned parameters',type='primary'):
                try:
                    with st.spinner('Training best model, validating and creating rasters...'):
                        tuned=dict(params,**active['result']['best_params'])
                        res=train_and_predict(b,date,predictors,model,tuned,validation,test_fraction,int(seed),correction)
                        res['hyperparameters']=tuned
                        st.session_state.result=res
                        st.session_state.job_key=f'{model} | {date} | tuned | {datetime.now():%H:%M:%S}'
                    st.success('Tuned model trained and downscaled.')
                except Exception as exc: st.error(f'Model failed: {exc}')
        if st.button('Train model with current parameters',type='primary',disabled=not predictors):
            try:
                with st.spinner('Training, validating, predicting and correcting residuals...'):
                    res=train_and_predict(b,date,predictors,model,params,validation,test_fraction,int(seed),correction)
                    res['hyperparameters']=params.copy()
                    st.session_state.result=res
                    st.session_state.job_key=f'{model} | {date} | {datetime.now():%H:%M:%S}'
                st.success('Training and downscaling completed.')
            except Exception as exc: st.error(f'Model run failed: {exc}')
        if st.session_state.result:
            st.caption('Results correspond to last completed training run; changing controls does not retrain.')
            st.write('**Last run:**',st.session_state.job_key)
            performance_panel(st.session_state.result)

elif page=='Map Analyzer':
    st.subheader('3 · Four-map raster analyzer')
    if result_ready():
        res=st.session_state.result
        st.caption(f"{res['model_name']} · {res['date']} · {res['correction']} residual correction. All products are rendered as continuous raster cells, not point markers.")
        meta=st.session_state.bundle.raster_meta or {}
        a,b=st.columns(2)
        with a: raster_map(res['coarse'],st.session_state.bundle.target,'Observed GRACE (coarse)',meta.get('coarse',{}).get(res['date']))
        with b: raster_map(res['coarse'],'predicted','ML predicted GRACE (coarse)',meta.get('coarse',{}).get(res['date']))
        a,b=st.columns(2)
        with a: raster_map(res['coarse'],'residual','Observed − predicted residual (coarse)',meta.get('coarse',{}).get(res['date']))
        with b: raster_map(res['fine'],'downscaled','Downscaled GRACE (fine)',meta.get('fine',{}).get(res['date']))

elif page=='Statistical Analyzer':
    st.subheader('4 · Model evaluation and hyperparameter optimization')
    if st.session_state.tuning:
        tuning_panel(st.session_state.tuning['result'])
        st.divider()
    if result_ready():
        res=st.session_state.result
        st.write('**Final model parameters:**',res.get('hyperparameters',{}))
        performance_panel(res)
        st.divider()
        st.markdown('### Feature importance (100%-refit model)')
        estimator=res['model'].steps[-1][1]
        if hasattr(estimator,'feature_importances_'):
            imp=pd.DataFrame({'Predictor':res['predictors'],'Importance':estimator.feature_importances_}).sort_values('Importance',ascending=False)
            st.plotly_chart(px.bar(imp,x='Predictor',y='Importance',title='Model feature importance'),use_container_width=True)
        else: st.info('Native feature importance not available for this estimator.')

elif page=='Download':
    st.subheader('5 · Download model products')
    if result_ready():
        res=st.session_state.result
        st.download_button('Coarse predictions and residuals (CSV)',csv_bytes(res['coarse']),f"coarse_{res['date']}.csv",'text/csv')
        st.download_button('Fine predictions and downscaled values (CSV)',csv_bytes(res['fine']),f"fine_{res['date']}.csv",'text/csv')
        for stage,key in [('Training (80%)','training'),('Testing (20%)','heldout'),('Overall (100%)','overall')]:
            st.download_button(f'{stage} predictions (CSV)',csv_bytes(res[key]),f"{key}_{res['date']}.csv",'text/csv',key=f'download_{key}')
        st.download_button('Three-stage metrics (CSV)',csv_bytes(pd.DataFrame([{'Stage':stage,**res['stage_metrics'][stage]} for stage in res['stage_metrics']])),f"performance_{res['date']}.csv",'text/csv',key='download_all_metrics')
        st.download_button('Model metrics (JSON)',json.dumps({'model':res['model_name'],'date':res['date'],'predictors':res['predictors'],'metrics':res['metrics'],'stage_metrics':res['stage_metrics'],'validation':res['validation'],'residual_correction':res['correction']},indent=2).encode(),f"metrics_{res['date']}.json",'application/json')
        st.markdown('**GeoTIFF raster exports**')
        st.caption('Raster ZIP imports preserve the original grid. CSV imports infer a regular EPSG:4326 grid from X/Y pixel centers; irregular CSVs may not be rasterizable.')
        choice=st.selectbox('Product',['Observed coarse','Predicted coarse','Residual coarse','Predicted fine','Interpolated residual fine','Downscaled fine'])
        source,col={'Observed coarse':('coarse',st.session_state.bundle.target),'Predicted coarse':('coarse','predicted'),'Residual coarse':('coarse','residual'),'Predicted fine':('fine','predicted'),'Interpolated residual fine':('fine','residual_interp'),'Downscaled fine':('fine','downscaled')}[choice]
        if st.button('Prepare GeoTIFF'):
            try:
                metadata=st.session_state.bundle.raster_meta
                template=metadata[source].get(res['date']) if metadata else None
                data=rasterize_table(res[source],col,template)
                st.session_state['tif_export']=(choice,res['date'],data)
                st.success('GeoTIFF prepared.')
            except Exception as exc: st.error(f'GeoTIFF export failed: {exc}')
        exported=st.session_state.get('tif_export')
        if exported and exported[:2]==(choice,res['date']):
            st.download_button('Download GeoTIFF',exported[2],f"{choice.lower().replace(' ','_')}_{res['date']}.tif",'image/tiff')
        st.warning('For reproducibility, record predictor units, anomaly baseline, raster CRS, model settings and validation design alongside exported products.')


elif page=='About Tool':
    st.subheader('About Geo-SMART ML+')
    if logo.exists(): st.image(str(logo),width=360)
    st.markdown('''**Geo-SMART — Global Earth Observation and AI-enabled Scalable Mapping and Decision-Relevant Water Assessment Tool** — is an interactive Google Earth Engine platform for assessing terrestrial water storage and groundwater storage changes using GRACE/GRACE-FO satellite observations, environmental predictors, and machine-learning-based geospatial downscaling.

The platform supports mapping, model evaluation, interpretation, time-series analysis, and raster downloads. Its analysis capabilities include Random Forest, Gradient Tree Boosting, CART, and Support Vector Machine approaches.

**Geo-SMART ML+** is the Python-based extension of the original Geo-SMART framework. It expands the available modeling capabilities through 12 machine-learning and spatial modeling algorithms, hyperparameter optimization, spatial-block and random validation, optional residual correction, and georeferenced fine-resolution raster exports. Users can import datasets prepared using the original Geo-SMART application and conduct flexible, customized downscaling experiments.

[Original Geo-SMART platform](https://ral.ucar.edu/products/geo-smart) | [Geo-SMART ML+ source code and documentation](https://github.com/arfan1994/geosmart-ml-studio)

### Team

- **Arfan Arshad** — Oklahoma State University, USA; NSF National Center for Atmospheric Research, USA; National University of Sciences and Technology (NUST), Pakistan
- **Cenlin He** — NSF National Center for Atmospheric Research, USA
- **Ali Mirchi** — Oklahoma State University, USA

### Contact Person

**Dr. Arfan Arshad**

- [aarshad@okstate.edu](mailto:aarshad@okstate.edu)
- [aarshad@igis.nust.edu.pk](mailto:aarshad@igis.nust.edu.pk)
- [arfanarshad52@gmail.com](mailto:arfanarshad52@gmail.com)

### Selected References

- Arshad et al. (2025), *Journal of Hydrology: Regional Studies* — https://doi.org/10.1016/j.ejrh.2025.102552
- Arshad et al. (2024), *Water Resources Research* — https://doi.org/10.1029/2023WR035882
- Arshad et al. (2024), *Journal of Hydrology* — https://doi.org/10.1016/j.jhydrol.2023.130535
- Noor et al. (2023), *Remote Sensing* — https://doi.org/10.3390/rs15020318
- Arshad et al. (2021), *Science of the Total Environment* — https://doi.org/10.1016/j.scitotenv.2021.147140
- Arshad et al. (2022), *Science of the Total Environment* — https://doi.org/10.1016/j.scitotenv.2022.156044
''')
