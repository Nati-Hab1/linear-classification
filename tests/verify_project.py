"""Standalone verification checks for the dataset and notebook Perceptron class.

Run from the repository root with:
    python tests/verify_project.py
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data_banknote_authentication.csv"
NOTEBOOK_PATH = REPO_ROOT / "Banknote_Authentication_Perceptron.ipynb"

EXPECTED_COLUMNS = [
    "Variance_Wavelet",
    "Skewness_Wavelet",
    "Curtosis_Wavelet",
    "Image_Entropy",
    "Class",
]


def load_perceptron_class(notebook_path: Path = NOTEBOOK_PATH) -> type:
    """Load the Perceptron class definition directly from the notebook."""
    with notebook_path.open(encoding="utf-8") as handle:
        notebook = json.load(handle)

    for cell in notebook.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if "class Perceptron:" in source:
            namespace = {"np": np}
            exec(compile(source, str(notebook_path), "exec"), namespace)
            return namespace["Perceptron"]

    raise LookupError(f"Could not find 'class Perceptron' in {notebook_path}")


class DatasetVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not DATA_PATH.is_file():
            raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
        cls.df = pd.read_csv(DATA_PATH)

    def test_expected_columns_and_numeric_features(self) -> None:
        self.assertEqual(list(self.df.columns), EXPECTED_COLUMNS)
        for col in EXPECTED_COLUMNS[:-1]:
            self.assertTrue(
                pd.api.types.is_numeric_dtype(self.df[col]),
                f"Expected numeric dtype for feature column '{col}'",
            )

    def test_shape_and_no_missing_values(self) -> None:
        self.assertEqual(self.df.shape, (1372, 5))
        self.assertEqual(int(self.df.isna().sum().sum()), 0)

    def test_class_labels_and_counts(self) -> None:
        counts = self.df["Class"].value_counts().sort_index().to_dict()
        self.assertEqual(counts, {0: 762, 1: 610})

    def test_duplicate_row_count(self) -> None:
        duplicates = int(self.df.duplicated().sum())
        self.assertEqual(duplicates, 24)
        self.assertEqual(len(self.df.drop_duplicates()), 1348)


class PerceptronTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.Perceptron = load_perceptron_class()
        cls.X_sep = np.array(
            [
                [-2.0, -2.0],
                [-1.5, -1.0],
                [-1.0, -1.5],
                [1.0, 1.5],
                [1.5, 1.0],
                [2.0, 2.0],
            ],
            dtype=float,
        )
        cls.y_sep = np.array([0, 0, 0, 1, 1, 1], dtype=int)

    def test_fit_returns_self(self) -> None:
        model = self.Perceptron(learning_rate=0.01, epochs=10, random_state=42)
        returned = model.fit(self.X_sep, self.y_sep)
        self.assertIs(returned, model)

    def test_converges_on_linearly_separable_data(self) -> None:
        model = self.Perceptron(learning_rate=0.1, epochs=50, random_state=42)
        model.fit(self.X_sep, self.y_sep)
        preds = model.predict(self.X_sep)

        self.assertEqual(model.errors[-1], 0)
        np.testing.assert_array_equal(preds, self.y_sep)

    def test_prediction_shape_and_binary_values(self) -> None:
        model = self.Perceptron(learning_rate=0.01, epochs=20, random_state=42)
        model.fit(self.X_sep, self.y_sep)
        preds = model.predict(self.X_sep)

        self.assertEqual(preds.shape, self.y_sep.shape)
        self.assertTrue(set(np.unique(preds)).issubset({0, 1}))

    def test_reproducibility_with_random_state(self) -> None:
        model_a = self.Perceptron(learning_rate=0.05, epochs=30, random_state=42)
        model_b = self.Perceptron(learning_rate=0.05, epochs=30, random_state=42)
        model_a.fit(self.X_sep, self.y_sep)
        model_b.fit(self.X_sep, self.y_sep)

        np.testing.assert_array_equal(model_a.weights, model_b.weights)
        self.assertEqual(model_a.bias, model_b.bias)
        self.assertEqual(model_a.errors, model_b.errors)

    def test_step_function_threshold_at_zero(self) -> None:
        model = self.Perceptron()
        model.weights = np.array([1.0, 0.0])
        model.bias = 0.0

        samples = np.array([[-0.001, 5.0], [0.0, 5.0], [0.001, -5.0]])
        np.testing.assert_array_equal(model.predict(samples), np.array([0, 1, 1]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
