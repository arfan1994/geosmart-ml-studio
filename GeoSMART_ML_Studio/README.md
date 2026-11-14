# Geo-SMART ML Studio — Streamlit Community Cloud

A browser-based prototype translating the Geo-SMART R export → training → residual-corrected downscaling workflow into Python. The user does not install Python or R when accessing the hosted site.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository (for example `geosmart-ml-studio`).
2. Upload **all files and folders** in this package to the repository root, including `.streamlit/config.toml` and `core/engine.py`.
3. Visit https://share.streamlit.io/ and choose **Create app** / **Deploy an app**.
4. Select the repository, branch `main`, and entrypoint `app.py`. Deploy. Streamlit installs `requirements.txt` on its server.
5. Open the resulting website and import your own Geo-SMART coarse/fine datasets.

Cloud deployment requires a GitHub account and access to Streamlit Community Cloud. The app is not automatically published by this package. Resource limits, build success, and availability depend on the hosting provider.

## Accepted inputs

**CSV mode:** Two CSVs (coarse and fine). Both require `X`, `Y` or `Xcoord`, `Ycoord`; matching numeric predictor column names; `Month` (e.g. `2-Apr`) or `date` (`YYYY-MM`). Coarse also requires `lwe_thickness`, `TWSA`, `GWSA`, or a user-specified target column. CSV coordinate columns must be longitude and latitude in WGS84 for accurate maps and GeoTIFF inference. Fine CSV should omit the GRACE target. CSV rows may represent multiple months.

**ZIP mode:** Two ZIP archives, one for coarse GeoTIFFs and one for fine GeoTIFFs. Each TIFF is one variable for one period, named `YYYYMM_variable.tif` or `YYYY-MM_variable.tif` (e.g. `200404_lwe_thickness.tif`, `200404_NDVI.tif`). Within each ZIP, rasters belonging to the same month must have identical dimensions, affine transforms and CRS. The ZIPs may have different resolutions. Rasters are sampled at native pixel centers automatically; no ArcGIS point conversion needed. The prototype limits individual TIFFs to one million pixels and ZIPs to 500 TIFFs; Streamlit upload cap is 150 MB per file. Very large global datasets require a stronger backend.

## Processing and methodology

- Train model on coarse GRACE target and co-located coarse environmental predictors.
- Evaluate via random holdout or approximate spatial block holdout; **do not** report training-fit scores as validation.
- Refit final estimator on all valid coarse training observations.
- Predict coarse target, calculate `observed - predicted` residuals.
- Predict fine target, interpolate coarse residuals (nearest or linear with nearest fallback), calculate `downscaled = predicted_fine + residual_interpolated`.
- Save observed, predicted, residual and downscaled products in CSV or GeoTIFF.

**Not yet implemented:** RFgwr/SpatialML, GWR residual correction, automatic hyperparameter tuning, batch model fitting across dates, cloud job queue, permanent dataset storage, and GRACE coarse-scale mass conservation. The prototype's nearest/linear residual interpolation is scientifically distinct from your existing R GRF/GWR correction. Do not assume equivalence until benchmarked.

## Models

Random Forest, XGBoost, LightGBM, CART, SVM, ANN (scikit-learn MLP), HistGradientBoosting. The ANN is a basic feedforward MLP, not a deep spatiotemporal neural network.

## Performance and security

This app performs training in the Streamlit process; resource-intensive runs may exceed Community Cloud memory/time limits. For large datasets, deploy the same interface with a cloud job queue and object storage. Do not upload confidential or licensed data to a publicly shared demo without appropriate controls. Imported files live in the session and are not deliberately persisted by this app.

## Local developer test (optional)

```bash
python -m pip install -r requirements.txt
streamlit run app.py
python -m unittest discover -s tests
```

## Project layout

- `app.py` — interactive Streamlit interface
- `core/engine.py` — raster ingestion, model training, validation, residual correction and GeoTIFF export
- `.streamlit/config.toml` — Geo-SMART blue theme and upload limits
- `requirements.txt` — hosted Python dependencies
- `tests/test_engine.py` — synthetic-data smoke tests

## CSV import fix (November 2026)
The importer now recognizes wide Geo-SMART/ArcGIS CSV exports with date-prefixed variables such as `to_202101.201901_201901_NDVI` and `to_202101.201901_201901_lwe_thickness`. It reshapes these into one row per location/month, identifies the unprefixed `lwe_thickness` response, and excludes GRACE response aliases from the predictor list. It also preserves the existing long-table CSV and GeoTIFF ZIP workflows. If a wide CSV is particularly large, Community Cloud memory limits may still require smaller regional/monthly exports.

To apply this fix to an existing Streamlit Community Cloud deployment, replace `core/engine.py` in the GitHub repository (or upload all updated source files), commit changes, and reboot/redeploy the app. Then re-import the original coarse and fine CSVs. The expected predictor count is approximately the number of environmental variables per month, not the total number of date-prefixed columns.


### GeoTIFF ZIP filename correction (November 2026)
Geo-SMART raster names may include an export date prefix, for example `to_202101.201901_201901_NDVI.tif`. The ZIP importer uses the final valid YYYYMM token as the observation month and excludes the internal `_pixel` grid index from environmental predictors. Re-upload both ZIP archives after deploying this version.


## GWR model (new)
Select **GWR** under Model Training. Adjust adaptive neighbors (default 50) and ridge stabilization (default 0.01). GWR uses adaptive bi-square geographic weighting and local linear regression on standardized predictors. Coordinate distances are approximated in kilometers using a local latitude scaling; use a projected-coordinate implementation for continental/global extents or across the antimeridian. The model is a separate option from RFgwr, which is not yet implemented. Validate against independent data before scientific use.
