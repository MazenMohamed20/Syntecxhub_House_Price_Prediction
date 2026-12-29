import numpy as np
import pandas as pd
from sklearn import linear_model, metrics, model_selection
import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

FEATURES = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF',
            'FullBath', 'YearBuilt', 'YearRemodAdd', 'LotArea',
            'OverallCond', 'Fireplaces', 'BedroomAbvGr', 'TotRmsAbvGrd',]


def load_data(path=BASE_DIR / "train.csv"):
    """Read the Kaggle training file and fill the missing LotFrontage values."""
    data = pd.read_csv(path)

    if data.isnull().sum().sum():
        print(f"There are missing values in the dataset.{data.isnull().sum().sum()} missing values in total.")

    data["LotFrontage"] = data["LotFrontage"].fillna(data["LotFrontage"].median())

    return data


def split(data, test_size=0.2, random_state=42):
    """Features and log price, split into a training and a test set."""
    x = data[FEATURES]
    y = np.log(data["SalePrice"])

    return model_selection.train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )


def train(x_train, y_train):
    model = linear_model.LinearRegression()
    model.fit(x_train, y_train)

    return model


def evaluate(model, x_test, y_test):
    """Root mean squared error in log units, and R-squared."""
    y_pred = model.predict(x_test)

    rmse = np.sqrt(metrics.mean_squared_error(y_test, y_pred))
    r2 = metrics.r2_score(y_test, y_pred)

    return rmse, r2


def main():
    data = load_data()
    data_clear = data.copy()
    data_clear.to_csv(BASE_DIR / "data_clear.csv", index=False)  # the cleaned dataset, saved next to this script

    x_train, x_test, y_train, y_test = split(data_clear)
    model = train(x_train, y_train)

    rmse, r2 = evaluate(model, x_test, y_test)
    print(f"Root Mean Squared Error: {rmse}")
    print(f"R-squared: {r2}")

    with open(BASE_DIR / "house_price_model.pkl", "wb") as file:
        pickle.dump(model, file)

    print("Model saved successfully.")


if __name__ == "__main__":
    main()
