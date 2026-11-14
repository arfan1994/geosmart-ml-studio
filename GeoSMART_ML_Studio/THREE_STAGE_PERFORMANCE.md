# Three-stage performance evaluation

The model is fitted to the training partition (nominal 80%) and scored on **training** and **held-out testing** (nominal 20%). A new clone is fitted to **all valid coarse observations** and scored on the same 100% of observations; this is an **in-sample refit score**, not independent generalization performance. That 100%-fit model produces the coarse predictions, residuals, fine predictions, and downscaled GRACE raster. All three stages report R², RMSE, MAE, bias (predicted minus observed), and N. Each stage has its own observed-versus-predicted scatterplot, 1:1 line, residual histogram, and CSV export. Metrics are for **uncorrected coarse-scale ML predictions**, not residual-corrected fine-scale GRACE.

With spatial-block validation, group sizes mean the split is approximately, not exactly, 80/20. Training and testing metrics are from the same 80%-fit estimator. The overall metric uses a separate refit on all coarse data.
