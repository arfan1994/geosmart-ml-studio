# Geo-SMART advanced models v6

Models: RF, XGBoost, LightGBM, CART, histogram gradient boosting, GWR, CatBoost, Extra Trees, RFgwr, EBM. SVM and ANN removed.

**RFgwr:** A new, computationally bounded approximation using spatial anchor-local Random Forests and a global RF, NOT an exact implementation of R `SpatialML::grf`. Adaptive bandwidth is defined as a number of nearest coarse samples per anchor; prediction uses the nearest local anchor. Local/global weights adjustable. Limited to 150 trees per forest to reduce Community Cloud memory/time requirements. Evaluate separately against R before publishing scientific equivalence claims.

**EBM:** Additive explainable boosting with interactions disabled for predictable cloud runtime.

Three-stage metrics: 80% training, 20% testing, and 100% refit in-sample; original GeoTIFF importer and residual correction retained.

Upload all files from this folder to the GitHub repo root, commit, and reboot Streamlit Community Cloud. Dependency builds may take time. If Cloud memory is insufficient, use fewer RFgwr anchors or smaller trees, or move processing to a paid backend.
