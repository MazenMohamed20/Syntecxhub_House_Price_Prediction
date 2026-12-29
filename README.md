<p align="center">
  <img src="https://raw.githubusercontent.com/MazenMohamed20/MazenMohamed20/main/assets/29-repo-house-price.png" alt="house-price" width="100%">
</p>

# House Price Prediction

Predict house sale prices with a linear regression on 12 hand-picked features from the Kaggle House Prices dataset.

This is a small supervised-learning project from the SyntecxHub machine learning track (Week 1). It is a learning project, not a production valuation model.

## What it does

`main.py` loads the Kaggle "House Prices: Advanced Regression Techniques" training file, fills the missing `LotFrontage` values with the median, trains a linear regression on 12 numeric features, and saves the model. `predict.py` loads it and prices one example house.

Features used: `OverallQual`, `GrLivArea`, `GarageCars`, `TotalBsmtSF`, `FullBath`, `YearBuilt`, `YearRemodAdd`, `LotArea`, `OverallCond`, `Fireplaces`, `BedroomAbvGr`, `TotRmsAbvGrd`.

The target is `log(SalePrice)`. The model predicts log price and `predict.py` converts it back with `exp`.

## Results

Held-out 20% split (292 of 1,460 rows, `random_state=42`). Re-running `main.py` on the data in this repository reproduces these numbers.

| Metric | Value |
| --- | --- |
| RMSE (on log price) | 0.155 |
| R² | 0.871 |

RMSE is in log units, so it is not a dollar amount. Roughly, it means predictions are typically within about 15% of the true price.

## Stack

Python, pandas, NumPy, scikit-learn, pickle.

## Repository layout

```
main.py                  training script
predict.py               loads the model and prices one example
tests/test_pipeline.py   tests for the data, the pipeline and the saved model
requirements.txt         pandas, numpy and scikit-learn
house_price_model.pkl    saved model
train.csv                Kaggle training data (1,460 rows, 81 columns)
data_clear.csv           copy of the data after the LotFrontage fill
.github/workflows/tests.yml  runs the tests on every push
```

## Run it locally

```bash
git clone https://github.com/MazenMohamed20/Syntecxhub_House_Price_Prediction.git
cd Syntecxhub_House_Price_Prediction
pip install -r requirements.txt
```

Both scripts read and write their files next to themselves, so they run from any directory without edits.

```bash
python main.py      # train, evaluate, save
python predict.py   # price one example house
```

`predict.py` prints the price of the example house it carries: `$197835.72`. The saved `house_price_model.pkl` was pickled with scikit-learn 1.8.0; another version loads it with an `InconsistentVersionWarning` but the predictions are the same, and re-running `main.py` replaces the file with one from your own version.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests run the pipeline on the data in this repository: 1,460 rows and 81 columns, all 12 features present, `LotFrontage` filled, the documented 1,168/292 split, and the README's RMSE 0.155 and R² 0.871 reproduced to three decimals. They also load the saved model and check that it still prices the example house at `$197835.72`.

`.github/workflows/tests.yml` runs them on every push to `main` and on every pull request. A red run means either the data in `train.csv` changed, or the pipeline no longer reproduces the numbers this README quotes. It does not check anything about other datasets, because the repository only has this one.

## Limitations

- Only 12 numeric features. Categorical columns such as neighbourhood are not used.
- One random split and no cross-validation.
- Plain linear regression with no regularisation or feature scaling.
- The data is the Kaggle training file only; there is no held-out competition submission.

## Author

Mazen Mohamed Fayez, [@MazenMohamed20](https://github.com/MazenMohamed20)
