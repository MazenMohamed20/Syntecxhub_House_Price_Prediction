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
house_price_model.pkl    saved model
train.csv                Kaggle training data (1,460 rows, 81 columns)
data_clear.csv           copy of the data after the LotFrontage fill
```

## Run it locally

```bash
git clone https://github.com/MazenMohamed20/Syntecxhub_House_Price_Prediction.git
cd Syntecxhub_House_Price_Prediction
pip install pandas numpy scikit-learn
```

Both scripts use absolute Windows paths from the author's machine (`E:\SYNTECXHUB\...`). Change them to local paths (for example `train.csv` and `house_price_model.pkl`) before running.

```bash
python main.py      # train, evaluate, save
python predict.py   # price one example house
```

## Limitations

- Only 12 numeric features. Categorical columns such as neighbourhood are not used.
- One random split and no cross-validation.
- Plain linear regression with no regularisation or feature scaling.
- Hardcoded local paths (see above).

## Author

Mazen Mohamed Fayez, [@MazenMohamed20](https://github.com/MazenMohamed20)


