import pickle
import numpy as np
import pandas as pd
from pathlib import Path

from main import FEATURES

BASE_DIR = Path(__file__).resolve().parent

# One example house: quality 7, 1710 sq ft above ground, 2 garage cars, 856 sq ft basement,
# 2 full baths, built 2003, remodelled 2003, 8450 sq ft lot, condition 5, no fireplace,
# 3 bedrooms, 8 rooms in total.
SAMPLE = [[7, 1710, 2, 856, 2, 2003, 2003, 8450, 5, 0, 3, 8]]


def load_model(path=BASE_DIR / "house_price_model.pkl"):
    with open(path, "rb") as file:
        return pickle.load(file)


def predict_price(model, sample=SAMPLE):
    """The model predicts log price, so the result is converted back with exp."""
    prediction = model.predict(pd.DataFrame(sample, columns=FEATURES))

    return float(np.exp(prediction[0]))


if __name__ == "__main__":
    model = load_model()
    print(f"Predicted Sale Price for the sample: ${predict_price(model):.2f}")
