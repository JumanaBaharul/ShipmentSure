# ShipmentSure

Predict whether an e-commerce shipment will arrive on time. The project compares classifiers using the shipping records in [Train.csv](E-Commerce%20%20Shipping%20Data/Train.csv).

## Start here

Open [Shipment Sure](Shipment%20Sure.ipynb) for the main experiment. Run from the repository root in a fresh Python environment.

```sh
python -m pip install jupyterlab pandas numpy matplotlib seaborn plotly scikit-learn xgboost lightgbm shap joblib
python -m jupyterlab "Shipment Sure.ipynb"
```

The notebook reads the bundled CSV directly. The source directory has two spaces between “Commerce” and “Shipping”. The ZIP is optional.

## Notebook guide

| Question | Notebook |
| --- | --- |
| What does the dataset contain? | [Exploratory analysis](EDA.ipynb) |
| Which features are considered? | [Feature engineering](Feature_Engineering.ipynb) |
| How are models compared? | [Main experiment](Shipment%20Sure.ipynb) |
| How was a separate split explored? | [Tuning experiment](Model_Building_%26_Hyperparameter_Tuning.ipynb) |

## Evaluation

The main notebook uses the binary target `Reached.on.Time_Y.N` and a stratified 80/20 split with seed 42. Compare logistic regression with tree ensembles using the same split. Inspect precision, recall and F1 alongside accuracy to see the cost of missed delays and false alarms.

The separate tuning notebook uses a 70/15/15 split and Kaggle-specific paths. Its metrics are not directly comparable with the main experiment. No fresh model training or independent replication is implied.
