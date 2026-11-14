# Geo-SMART

**Global Earth Observation and AI-enabled Scalable Mapping and Decision-Relevant Water Assessment Tool**

Cloud-hosted Streamlit application for machine-learning-based GRACE/GRACE-FO downscaling.

## Features

- Coarse and fine monthly GeoTIFF ZIP / CSV import, preserving date and raster geometry.
- Random Forest, XGBoost, LightGBM, CatBoost, Extra Trees, CART, Histogram Gradient Boosting, GWR, RFgwr, Explainable Boosting Machine, GWGB and NGBoost.
- Model-specific hyperparameter controls with both sliders and numeric entry fields.
- Optional resource-limited randomized hyperparameter search with table, plots, and best-parameter retraining.
- Training (80%), held-out testing (20%), and overall (100%) model fit metrics and plots.
- Four georeferenced raster overlays (observed coarse, predicted coarse, residual coarse, downscaled fine).
- GeoTIFF, CSV and performance exports.
- Geo-SMART branding, logo, team and selected references.

## Quick deployment

See [DEPLOY_THIS_VERSION.md](DEPLOY_THIS_VERSION.md). For Streamlit Community Cloud, `app.py` is the entrypoint.

## Scientific notes

The 100% score is an **in-sample** score, not an independent test result. Hyperparameter search is conducted on an inner training/validation partition; the outer test set remains held out. Spatial-block splitting is approximate. GWR, RFgwr and GWGB are Python implementations and are not numerical equivalents of specific R implementations. Raster color scales use the 2nd–98th percentiles for display; the underlying GeoTIFF values are not clipped. The image overlay is a display product, not a resampling of downloaded analysis values.

## GEE-style hyperparameter response curves

The Statistical Analyzer now provides deterministic grid-search results, a ranked best-parameter table, and RMSE-versus-parameter curves grouped by other hyperparameters. See `HYPERPARAMETER_GRID_GUIDE.md`.
