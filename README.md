# Predictive Maintenance for Industrial Machines

Predicts machine failure from sensor readings using the synthetic [AI4I 2020 dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (10,000 records, 3.4% failures).

## Method
- Removed ID columns and the five failure-type flags, which would leak the answer.
- Added temperature difference, power and tool wear x torque features.
- Compared logistic regression, random forest and XGBoost with 5-fold cross-validation.
- Chose the alert threshold (0.297) from training data, using F2 to favour recall.

## Results
Cross-validation PR-AUC: random forest 0.893, XGBoost 0.860, logistic regression 0.458.

Random forest on the 2,000-record test set:

| Precision | Recall | F1 | PR-AUC |
|---|---|---|---|
| 0.90 | 0.82 | 0.86 | 0.87 |

It caught 56 of 68 failures with 6 false alarms.

## What drives predictions
![SHAP summary](shap.png)

High torque, high tool wear, high wear x torque, low temperature difference and low rotational speed tend to push towards failure. Power matters at its extremes.

## Limitations
The data is synthetic and its failures follow defined rules, so these results may not carry over to real machines.

## Run
Download `ai4i2020.csv` into this folder, then:

    pip install pandas numpy scikit-learn xgboost joblib
    python train.py

The SHAP plot was made in a notebook (needs `shap` and `matplotlib`):

    %run train.py
    import shap, matplotlib.pyplot as plt
    sv = shap.TreeExplainer(best)(X_test)
    shap.plots.beeswarm(sv[:, :, 1], show=False)
    plt.savefig("shap.png", bbox_inches="tight", dpi=150)
