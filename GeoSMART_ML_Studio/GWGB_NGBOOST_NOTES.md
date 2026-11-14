# New algorithms

- **GWGB:** geographically localized histogram gradient-boosting regressors trained on nearest coarse observations around KMeans spatial anchors. Predictions blend the closest local model with a global gradient-boosting model. This is an experimental approximation, not a validated standard GWGB implementation. Coordinates are assumed longitude/latitude in degrees for the spatial distance scaling.
- **NGBoost:** natural gradient boosting with a Normal conditional distribution; its predictive mean is used for all existing 80% training / 20% testing / 100% overall metrics and fine-grid downscaling. Prediction intervals and distribution maps are not included in this release.
- **TabPFN:** fully removed from model choices, Python imports, and dependencies.
- Other models, the verified ZIP importer, residual correction, and three-stage metrics remain unchanged.
