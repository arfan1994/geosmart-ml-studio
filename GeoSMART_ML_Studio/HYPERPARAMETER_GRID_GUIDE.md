# Hyperparameter grid search — GEE-style charts

This release replaces the former six-trial randomized search with deterministic combinations of parameter values. For Random Forest, the default grid tests 3 tree counts × 3 leaf sizes × 3 predictors-per-split settings = 27 models. Other algorithms use relevant parameter grids.

## How to use
1. Import coarse and fine data, select a month and a model.
2. Choose the model-specific hyperparameters as starting values.
3. The app proposes three values around each relevant starting value, then displays the total combination count.
4. Set **Maximum combinations** to the full grid count for complete response curves; a smaller limit samples the Cartesian grid deterministically and may leave gaps in curves.
5. Click **Run hyperparameter search**, then open **Statistical Analyzer**.
6. Review the best RMSE, ranked table, and grouped line charts. Click **Train using best tuned parameters** in Model Training to refit and generate final rasters.

## Validation and interpretation
Tuning uses the same inner validation split for every candidate within the outer 80% training partition. The 20% outer test partition is untouched until final model evaluation. Report the outer test metrics as predictive performance, not the best inner validation RMSE. Curves fix any parameter not shown on X or in the legend to its best-performing value, avoiding ambiguous mixtures of settings.

## Performance
Each combination trains a model. 27 RF models should be manageable for small monthly coarse grids, but spatial models (RFgwr, GWGB, GWR) and NGBoost may be slower on Streamlit Community Cloud. Keep model-specific grids small for these models.
