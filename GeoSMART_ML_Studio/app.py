"""Geo-SMART ML Studio — Streamlit Community Cloud edition."""
import io, json, zipfile
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from core.engine import ENGINE_VERSION, from_csv, read_raster_zip, validate_bundle, train_and_predict, rasterize_table, canonicalize

st.set_page_config(page_title='Geo-SMART ML Studio',page_icon='🌍',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
.stApp {background:#f4f7fb;} [data-testid="stSidebar"] {background:#eaf0f8;}
.hero {background:#28518C;color:white;padding:18px 24px;border-radius:8px;margin-bottom:12px;}
.hero h1 {font-size:1.7rem;margin:0;color:white;} .hero p{margin:5px 0 0;color:#e9f2ff;}
div.stButton>button[kind="primary"] {background:#28518C;color:white;border-radius:6px;}
[data-testid="stMetric"]{background:white;border:1px solid #dce5f0;padding:12px;border-radius:8px;}
</style>''',unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>Geo-SMART ML Studio</h1><p>Global Earth Observation & Machine Learning for GRACE Downscaling | Cloud Prototype</p></div>',unsafe_allow_html=True)

if 'bundle' not in st.session_state: st.session_state.bundle=None
if 'result' not in st.session_state: st.session_state.result=None
if 'job_key' not in st.session_state: st.session_state.job_key=None

with st.sidebar:
    st.markdown('### Geo-SMART ML Studio')
    st.caption(f'Engine: {ENGINE_VERSION}')
    page=st.radio('Navigation',['Data Manager','Model Training','Map Analyzer','Statistical Analyzer','Temporal Analyzer','Download','About Tool'],label_visibility='collapsed')
    st.divider()
    st.caption('Training is started manually. Changing maps or charts never retrains a model.')
    if st.session_state.bundle:
        b=st.session_state.bundle
        st.success(f'{len(b.dates)} common period(s) · {len(b.predictors)} predictor(s)')
    if st.session_state.result: st.info('Latest trained results available')

def ready():
    if st.session_state.bundle is None:
        st.warning('Import coarse and fine data in Data Manager first.')
        return False
    return True

def result_ready():
    if st.session_state.result is None:
        st.warning('Train a model under Model Training first.')
        return False
    return True

def csv_bytes(df): return df.to_csv(index=False).encode('utf-8')

def chart_map(df,col,title,max_points=20000):
    data=df[['X','Y',col]].dropna().copy()
    if len(data)>max_points: data=data.sample(max_points,random_state=42)
    if data.empty: st.warning('No mapped values.'); return
    fig=px.scatter_mapbox(data,lat='Y',lon='X',color=col,color_continuous_scale='RdBu_r',zoom=3,opacity=.75,height=380,hover_data={col:':.3f'},title=title)
    fig.update_traces(marker={'size':6})
    fig.update_layout(mapbox_style='open-street-map',margin=dict(l=0,r=0,t=40,b=0),coloraxis_colorbar_title='mm')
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
                st.session_state.bundle=bundle; st.session_state.result=None; st.session_state.job_key=None
            st.success('Data imported successfully.')
        except Exception as exc: st.error(f'Import failed: {exc}')
    if ready():
        b=st.session_state.bundle
        x,y,z=st.columns(3)
        x.metric('Coarse observations',f'{len(b.coarse):,}'); y.metric('Fine pixels',f'{len(b.fine):,}'); z.metric('Matching dates',len(b.dates))
        st.write('**Available periods:**',', '.join(b.dates[:40])+(' …' if len(b.dates)>40 else ''))
        st.write('**Matching predictors:**', ', '.join(b.predictors))
        st.caption(f'Import verified with engine {ENGINE_VERSION}')
        for w in b.warnings: st.warning(w)
        with st.expander('Preview imported tables'):
            st.write('Coarse'); st.dataframe(b.coarse.head(10)); st.write('Fine'); st.dataframe(b.fine.head(10))

elif page=='Model Training':
    st.subheader('2 · Model training and GRACE downscaling')
    if ready():
        b=st.session_state.bundle
        l,r=st.columns([1,1])
        with l:
            date=st.selectbox('Observation period',b.dates)
            model=st.selectbox('ML algorithm',['Random Forest','XGBoost','LightGBM','CatBoost','Extra Trees','CART','Hist Gradient Boosting','GWR','RFgwr','Explainable Boosting Machine','GWGB','NGBoost'])
            predictors=st.multiselect('Environmental predictors',b.predictors,default=b.predictors)
            validation=st.selectbox('Validation design',['Spatial blocks','Random 80/20'],help='Spatial blocks hold out geographic grid blocks; random holdout may overstate performance with spatial autocorrelation.')
            test_fraction=st.slider('Test fraction',.1,.4,.2,.05)
            correction=st.selectbox('Residual correction',['Nearest','Linear','None'],help='Nearest: assign residual of closest coarse cell. Linear: triangulated interpolation, nearest outside convex hull. None: uncorrected fine ML prediction. Not equivalent to GWR residual correction.')
        with r:
            st.markdown('**Hyperparameters**')
            trees=st.slider('Trees / boosting iterations',50,500,150,25)
            depth=st.slider('Maximum tree depth',2,15,6)
            leaf=st.slider('Minimum leaf samples',1,15,2)
            learning_rate=st.select_slider('Boosting learning rate',options=[.01,.03,.05,.1,.2],value=.05)
            gwr_neighbors=50; gwr_ridge=0.01
            rfgwr_neighbors=50; rfgwr_anchors=24; rfgwr_local_weight=0.7
            if model=='GWR':
                gwr_neighbors=st.slider('GWR adaptive neighbors',25,150,50,5)
                gwr_ridge=st.select_slider('GWR ridge stabilization',options=[0.0001,0.001,0.01,0.1,1.0],value=0.01)
            if model=='RFgwr':
                st.info('Cloud-bounded spatial RF: local forests at representative spatial anchors. This approximates, but does not reproduce, R SpatialML::grf.')
                rfgwr_neighbors=st.slider('RFgwr nearest coarse observations',20,150,50,5)
                rfgwr_anchors=st.slider('RFgwr local forest anchors',4,48,24,4)
                rfgwr_local_weight=st.slider('RFgwr local prediction weight',0.0,1.0,0.7,0.1)

            gwgb_neighbors=50; gwgb_anchors=12; gwgb_local_weight=0.7
            if model=='GWGB':
                st.info('Experimental spatially localized gradient boosting: nearest-neighbor local models at spatial anchors, blended with global boosting. Not a standardized GWGB implementation.')
                gwgb_neighbors=st.slider('GWGB nearest coarse observations',20,150,50,5)
                gwgb_anchors=st.slider('GWGB local model anchors',4,32,12,4)
                gwgb_local_weight=st.slider('GWGB local prediction weight',0.0,1.0,0.7,0.1)
            if model=='NGBoost':
                st.info('NGBoost predicts a conditional Normal distribution. The current downscaling workflow uses its predictive mean; full uncertainty mapping is not yet implemented.')
            seed=st.number_input('Random seed',0,999999,42)
        params=dict(trees=trees,depth=depth,leaf=leaf,learning_rate=learning_rate,gwr_neighbors=gwr_neighbors,gwr_ridge=gwr_ridge,rfgwr_neighbors=rfgwr_neighbors,rfgwr_anchors=rfgwr_anchors,rfgwr_local_weight=rfgwr_local_weight,gwgb_neighbors=gwgb_neighbors,gwgb_anchors=gwgb_anchors,gwgb_local_weight=gwgb_local_weight)
        if st.button('Train model and generate downscaled products',type='primary',disabled=not predictors):
            try:
                with st.spinner('Training, validating, predicting and correcting residuals...'):
                    res=train_and_predict(b,date,predictors,model,params,validation,test_fraction,int(seed),correction)
                    st.session_state.result=res
                    st.session_state.job_key=f'{model} | {date} | {datetime.now():%H:%M:%S}'
                st.success('Training and downscaling completed.')
            except Exception as exc: st.error(f'Model run failed: {exc}')
        if st.session_state.result:
            st.caption('Results correspond to the last completed training run; changing controls does not retrain.')
            st.write('**Last run:**',st.session_state.job_key)
            performance_panel(st.session_state.result)

elif page=='Map Analyzer':
    st.subheader('3 · Four-map spatial analyzer')
    if result_ready():
        res=st.session_state.result
        st.caption(f"{res['model_name']} · {res['date']} · {res['correction']} residual correction. Maps show a capped sample of raster-cell centers for browser performance.")
        a,b=st.columns(2)
        with a: chart_map(res['coarse'],st.session_state.bundle.target,'Observed GRACE (coarse)')
        with b: chart_map(res['coarse'],'predicted','ML predicted GRACE (coarse)')
        a,b=st.columns(2)
        with a: chart_map(res['coarse'],'residual','Observed − predicted residual (coarse)')
        with b: chart_map(res['fine'],'downscaled','Downscaled GRACE (fine)')

elif page=='Statistical Analyzer':
    st.subheader('4 · Model evaluation')
    if result_ready():
        res=st.session_state.result
        performance_panel(res)
        st.divider()
        st.markdown('### Feature importance (100%-refit model)')
        estimator=res['model'].steps[-1][1]
        if hasattr(estimator,'feature_importances_'):
            imp=pd.DataFrame({'Predictor':res['predictors'],'Importance':estimator.feature_importances_}).sort_values('Importance',ascending=False)
            st.plotly_chart(px.bar(imp,x='Predictor',y='Importance',title='Model feature importance'),use_container_width=True)
        else: st.info('Native feature-importance scores are not available for this estimator. Permutation importance is not calculated in this prototype.')
        st.caption('Three-stage prediction CSVs and metrics can be downloaded above.')

elif page=='Temporal Analyzer':
    st.subheader('5 · Temporal analysis')
    st.info('Batch monthly processing is not yet enabled in this Community Cloud prototype. The current trained model produces one selected period at a time; this panel summarizes the imported time coverage without fabricating predictions for unprocessed months.')
    if ready():
        b=st.session_state.bundle
        counts=b.coarse.groupby('date',as_index=False).agg(observations=(b.target,'count'),mean_grace=(b.target,'mean')).sort_values('date')
        st.plotly_chart(px.line(counts,x='date',y='mean_grace',markers=True,title='Mean observed coarse GRACE by available period'),use_container_width=True)
        st.dataframe(counts,use_container_width=True)

elif page=='Download':
    st.subheader('6 · Download model products')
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
    st.subheader('About Geo-SMART ML Studio')
    st.markdown('''**Purpose:** Browser-based machine learning and residual-corrected downscaling of GRACE/GRACE-FO water storage anomalies using coarse and fine environmental predictors exported from Geo-SMART.

**Scientific workflow:** (1) Match coarse/fine variables and dates; (2) train on coarse GRACE and coarse predictors; (3) evaluate on held-out coarse samples; (4) refit on all valid coarse samples; (5) predict fine-resolution variables; (6) interpolate coarse residuals and add them to fine predictions.

**Important limitations:** Spatial-block validation is approximate; no geographic-weighted residual model or mass-conservation constraint is implemented. Residual correction here uses nearest-neighbor or linear interpolation, which is **not** the same as the R geographically weighted residual-correction method. This app does not automatically connect to GEE assets. It is a single-user session-based Community Cloud prototype, not a distributed compute service.

**Data responsibility:** Upload only datasets you have permission to process. Public hosting requires appropriate privacy, storage and resource policies.

**Project:** Geo-SMART ML Studio — research prototype.''')
