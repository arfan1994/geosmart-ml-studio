# Geo-SMART interface update

- One primary tuning axis per model (the first grid parameter): e.g. `trees` or `gwr_neighbors`.
- A separate chart for each secondary parameter, grouped by its values, holding all other parameters at the best validation combination. Reverse-axis duplicates are removed.
- All tuning trials and the best-parameter table remain available.
- The logo is moved into a compact branded header; the sidebar is simplified.
- The Data Manager now includes a three-card landing introduction.
- No changes to the scientific engine or data importer.

## Deployment
Upload the contents of this folder to the root of your Streamlit GitHub repository, commit, and reboot the app if necessary.
