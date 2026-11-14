# Deploy Geo-SMART GWGB + NGBoost (v8)

1. Upload **all files** from this directory to the root of the GitHub repository used by Streamlit Community Cloud.
2. Confirm `requirements.txt` contains `ngboost` and does **not** contain `tabpfn`.
3. Commit changes and reboot the Streamlit app if necessary.
4. Confirm sidebar engine version `2026-11-14-gwgb-ngboost-v8`.
5. Import your coarse/fine ZIPs, then test NGBoost and GWGB on one month before running additional months.

GWGB is an experimental spatial-anchor approximation and may be slow on free Community Cloud. NGBoost returns its predicted mean for the existing downscaling and evaluation pipeline.
