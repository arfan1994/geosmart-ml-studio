# Verified Geo-SMART ZIP importer — deployment

This release was tested using the actual user-provided ZIPs:
- coarse_variables_201901_to_202101.zip
- FineResVariables_201901_to_202101.zip

Expected import: 24 dates (2019-01 through 2020-12), 7 predictors, 6120 coarse rows, 646464 fine rows.

## Critical deployment steps
1. Unzip this release. Upload ALL its contents to the ROOT of the GitHub repository used by Streamlit Community Cloud, preserving `core/engine.py` and `app.py`. Do not upload only the outer ZIP.
2. Commit changes to the branch configured in Streamlit Community Cloud (often `main`).
3. In Streamlit Community Cloud, open Manage app -> Reboot app. Refresh the browser.
4. Verify the left sidebar says `Engine: 2026-11-14-verified-zip-v3`. If this version is not displayed, your deployment is still using old code, a different branch, or a different repository.
5. Re-upload both ZIPs and press Import and validate. Expect 24 months and 7 predictors.

The ZIP archive names end in 202101 but their contents include 24 months ending in 202012, not January 2021.

The 255 coarse grid cells include missing GRACE values; for January 2019, 143 cells have nonmissing GRACE observations. The model drops missing response rows.
