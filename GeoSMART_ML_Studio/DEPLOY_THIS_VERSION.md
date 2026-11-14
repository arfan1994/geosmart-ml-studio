# Deploy Geo-SMART enhanced edition

1. Extract the ZIP file.
2. Replace the contents of your existing Streamlit Cloud GitHub repository with the files **inside** `GeoSMART_ML_Studio_Enhanced/` (not the containing directory). Include `.streamlit/`, `assets/`, `core/`, `requirements.txt`, and `app.py`.
3. Commit the changes to the branch your Streamlit app uses.
4. Reboot the app from **Manage app** if it does not automatically redeploy.
5. Import your coarse/fine GeoTIFF ZIPs. Open **Map Analyzer** to view the four raster overlays.
6. Under **Model Training**, select an algorithm to see only its relevant parameters. Each slider has a numeric entry box. Optionally run a small hyperparameter search, review results in **Statistical Analyzer**, and select **Train using best tuned parameters**.

## Hyperparameter optimization

A search uses an inner holdout drawn from the **outer 80% training set**. The held-out outer 20% test observations are not used for choosing parameters. The best candidate minimizes inner-validation RMSE. After selecting the best candidate, the app fits an 80% model for training/testing metrics and then a 100% model for final raster production.

A single inner holdout is a quick, resource-bounded screening procedure, not exhaustive nested cross-validation. The number of search trials is limited for Community Cloud. Local spatial models can be slow.

## Raster maps

The Map Analyzer rasterizes each product to the original GeoTIFF grid using the saved `_pixel` index and affine transform. The resulting raster is drawn as a georeferenced color overlay on an OpenStreetMap basemap. It is not a scatterplot of pixel centers. The display grid may be reduced to 600 pixels across for speed; downloaded GeoTIFFs retain the original resolution.

## Dependencies

`requirements.txt` includes Folium and Pillow for raster overlays. TabPFN is not installed. Existing optional NGBoost and EBM dependencies remain.
