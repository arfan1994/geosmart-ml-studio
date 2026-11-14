# TabPFN experimental integration

TabPFN is an additional **regression model**, not a SHAP feature. Existing algorithms, import logic, validation, residual correction and exports are unchanged.

The selected monthly data are used for 80% training and 20% held-out testing; a new TabPFN regressor is fitted on all valid coarse observations for overall (in-sample) performance and fine-resolution prediction. Prediction is batched to reduce memory pressure. The model is CPU-only on Community Cloud.

**Important**: TabPFN may download pretrained model weights at runtime, require acceptance of upstream model terms, or fail due to hosting RAM/CPU or network restrictions. Check upstream TabPFN model licensing and access requirements before publishing. It is not guaranteed to run on free Community Cloud. This release was syntax checked but not run against TabPFN in this environment.

If deployment fails due to TabPFN dependency size, deploy to a host with more memory/CPU, or use a dedicated inference service. No other models were changed.
