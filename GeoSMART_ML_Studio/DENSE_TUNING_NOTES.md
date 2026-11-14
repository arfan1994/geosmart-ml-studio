# Dense GEE-style tuning curves

The default Random Forest grid evaluates 15 tree counts from 25 to 500, crossed with leaf sizes 1, 2, 4 and mtry values 1, sqrt(p), p (up to 135 combinations). Tree count maximum and number of primary-axis values can be adjusted in the interface. The same 15-point primary axis applies to boosting iterations, CART depth, GWR bandwidth, and RFgwr neighborhood size. For boosting models, 15 tree values × 3 depths × 3 learning rates yields 135 combinations.

To produce complete curves, set Maximum combinations to the full grid size. Reducing it samples the Cartesian grid and may lead to gaps. All tuning candidates share an inner-validation split of the outer 80% training partition. The independent outer 20% test set is not used for tuning. Curves show RMSE on a non-zero-truncated automatic y-axis for easier comparison; read the axis scale carefully.

Cloud warning: 135 fits can be slow on Streamlit Community Cloud, especially for spatial models. Start with fewer primary-axis values for computationally expensive algorithms. Best parameters are the combination with lowest inner-validation RMSE, not necessarily the best on a different period or basin.
