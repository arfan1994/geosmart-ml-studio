<p align="center"><img src="GeoSMART_ML_Studio/assets/geosmart_logo.png" width="320" alt="Geo-SMART logo"></p>

# Geo-SMART ML+

**Global Earth Observation and AI-enabled Scalable Mapping and Decision-Relevant Water Assessment Tool**

**Advanced AI/ML Extension for Spatial Downscaling and Water Resources Assessment**

*Extending the original Google Earth Engine–based Geo-SMART framework with a broader suite of AI/ML algorithms, spatial modeling, hyperparameter optimization, and flexible downscaling capabilities.*

[![Launch application](https://img.shields.io/badge/Launch-Web%20Application-28518C)](https://geosmart-extension.streamlit.app/) [![Geo-SMART](https://img.shields.io/badge/Geo--SMART-NSF%20NCAR-28518C)](https://ral.ucar.edu/products/geo-smart)

## Overview

GRACE and GRACE-FO provide valuable observations of terrestrial water storage changes, but their coarse spatial resolution limits local-scale applications. Geo-SMART ML+ complements the Google Earth Engine Geo-SMART platform by enabling researchers to import prepared coarse- and fine-resolution Earth observation datasets, train and compare machine-learning models, evaluate performance, and generate georeferenced downscaled water storage estimates through an interactive web interface.

**[Launch Geo-SMART ML+](https://geosmart-extension.streamlit.app/)** | **[Original Geo-SMART product page](https://ral.ucar.edu/products/geo-smart)**

## Scientific workflow

```mermaid
flowchart TD
 A[Geo-SMART coarse GRACE and predictor data] --> C[Data preparation]
 B[Fine-resolution predictor data] --> C
 C --> D[Training and inner-validation tuning]
 D --> E[Independent coarse-scale testing]
 E --> F[Refit model using all coarse observations]
 F --> G[Fine-resolution prediction]
 G --> H[Optional residual correction]
 H --> I[Map visualization and GeoTIFF export]
```

## Application modules

| Module | Function |
| --- | --- |
| Data Manager | Import matching coarse and fine CSV tables or ZIP archives of GeoTIFF rasters. |
| Model Training | Select predictors and models, configure hyperparameters, and evaluate candidate settings. |
| Map Analyzer | Explore aligned coarse and fine-resolution raster products. |
| Statistical Analyzer | Inspect model performance and validation results. |
| Download | Export downscaled raster products and model metrics. |
| About Tool | Explore scientific background, development team and references. |

## Supported models

| Family | Algorithms |
| --- | --- |
| Tree ensembles | Random Forest, Extra Trees |
| Boosting | XGBoost, LightGBM, CatBoost, Hist Gradient Boosting |
| Regression trees | CART |
| Spatial models | GWR, RFgwr, GWGB |
| Other models | Explainable Boosting Machine, NGBoost |

RFgwr is an experimental anchor-based spatial Random Forest implementation and is not identical to R SpatialML::grf.

## Input data and quick start

1. Prepare coarse GRACE target data and matching coarse- and fine-resolution predictors using [Geo-SMART](https://ral.ucar.edu/products/geo-smart) or an equivalent preprocessing workflow.
2. Open the [web application](https://geosmart-extension.streamlit.app/) and navigate to Data Manager.
3. Upload matching CSV tables or ZIP archives containing rasters named `YYYYMM_variable.tif`.
4. Ensure predictor names match between coarse and fine datasets. The GRACE target belongs in the coarse dataset only.
5. Select a date, predictors, algorithm and validation design in Model Training. Run tuning or training manually.
6. Review maps and statistical results, then download the desired outputs.

Example raster filenames (illustrative, not bundled datasets):

```text
coarse.zip
  202201_TWSA.tif
  202201_NDVI.tif
  202201_ET.tif
fine.zip
  202201_NDVI.tif
  202201_ET.tif
```

Use consistent units, anomaly reference periods, coordinate systems and temporal coverage. Inspect the imported data before training.

## Model evaluation and scientific interpretation

The application supports random and spatial-block validation. Hyperparameter tuning uses an inner validation split within the training data; the outer test set is excluded from tuning. Training and testing metrics use the same fitted model. The overall model is subsequently refitted on all coarse observations, so its overall score is an in-sample measure, not independent validation.

Fine-resolution predictions are model-derived estimates, not direct high-resolution GRACE measurements. Coarse-scale predictive performance does not by itself establish fine-scale accuracy. Independent observations, where available, should be used to assess the reliability of downscaled products.

## Run locally

Python 3.11 is a suggested starting environment. The repository includes a dependency specification; compatibility with a particular operating system or Python environment should be checked.

```bash
git clone https://github.com/arfan1994/geosmart-ml-studio.git
cd geosmart-ml-studio/GeoSMART_ML_Studio
python -m venv .venv
```

Activate the environment on Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Then install dependencies and launch:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Repository structure

```text
GeoSMART_ML_Studio/
├── app.py              # Streamlit interface
├── requirements.txt    # Python dependencies
├── assets/             # Application branding
└── core/
    └── engine.py       # Data processing and ML engine
```

## Related resources and publications

- [Geo-SMART — NSF NCAR Research Applications Laboratory](https://ral.ucar.edu/products/geo-smart)
- [Geo-SMART and RStudio spatial downscaling framework](https://github.com/arfan1994/GeoSMART-and-Rstudio-Based-Spatial-Downscaling)
- Arshad et al. (2025), *Journal of Hydrology: Regional Studies*. [DOI](https://doi.org/10.1016/j.ejrh.2025.102552)
- Arshad et al. (2024), *Water Resources Research*. [DOI](https://doi.org/10.1029/2023WR035882)
- Arshad et al. (2024), *Journal of Hydrology*. [DOI](https://doi.org/10.1016/j.jhydrol.2023.130535)

## Geo-SMART development team

- **Arfan Arshad** — Oklahoma State University, USA; NSF National Center for Atmospheric Research, USA; National University of Sciences and Technology (NUST), Pakistan.
- **Cenlin He** — NSF National Center for Atmospheric Research, USA.
- **Ali Mirchi** — Oklahoma State University, USA.

## Contact Person

**Dr. Arfan Arshad**

- [aarshad@okstate.edu](mailto:aarshad@okstate.edu)
- [aarshad@igis.nust.edu.pk](mailto:aarshad@igis.nust.edu.pk)
- [arfanarshad52@gmail.com](mailto:arfanarshad52@gmail.com)

## Citation and support

When using the software, reference the repository URL, the commit or version used, and the relevant scientific publications above. Record model parameters, predictor sources, anomaly baseline, validation design and residual correction settings for reproducibility.

For technical questions or bug reports, use [GitHub Issues](https://github.com/arfan1994/geosmart-ml-studio/issues). Include the model, input format, software version and error message, without sharing sensitive data.

## License

A software license has not yet been specified in this documentation. Contact the repository owner regarding reuse and redistribution permissions.
