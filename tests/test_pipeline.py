"""Tests for the training pipeline and the saved model.

Run from the repository root:

    python -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(
    0,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."),
)

import main  # noqa: E402
import predict  # noqa: E402

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


class DataTests(unittest.TestCase):

    def setUp(self):
        self.data = main.load_data()

    def test_row_and_column_counts(self):
        self.assertEqual(len(self.data), 1460)
        self.assertEqual(self.data.shape[1], 81)

    def test_every_feature_is_present(self):
        for feature in main.FEATURES:
            self.assertIn(feature, self.data.columns)

    def test_lot_frontage_has_no_missing_values_left(self):
        self.assertEqual(int(self.data["LotFrontage"].isnull().sum()), 0)


class ModelTests(unittest.TestCase):

    def test_reproduces_the_numbers_in_the_readme(self):
        data = main.load_data()
        x_train, x_test, y_train, y_test = main.split(data)
        model = main.train(x_train, y_train)
        rmse, r2 = main.evaluate(model, x_test, y_test)

        self.assertAlmostEqual(rmse, 0.155, places=3)
        self.assertAlmostEqual(r2, 0.871, places=3)

    def test_test_split_is_the_documented_size(self):
        data = main.load_data()
        x_train, x_test, _, _ = main.split(data)

        self.assertEqual(len(x_test), 292)
        self.assertEqual(len(x_train), 1168)


class SavedModelTests(unittest.TestCase):

    def test_saved_model_predicts_the_documented_example(self):
        model = predict.load_model()

        self.assertAlmostEqual(predict.predict_price(model), 197835.72, places=2)


if __name__ == "__main__":
    unittest.main()
