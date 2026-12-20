# Banknote Authentication Using the Perceptron Algorithm

Assignment 2 (Linear Classification Methods). A Perceptron written from scratch in NumPy predicts the binary class of a banknote specimen from four wavelet-based image features in the UCI Banknote Authentication dataset (`data_banknote_authentication.csv`).

## Team Members

| No. | Name                  | University ID |
| --- | --------------------- | ------------- |
| 1   | Anania Girma          | UGR/1373/16   |
| 2   | Natnael Habteselassie | UGR/5666/16   |
| 3   | Mihret Tena           | UGR/4204/16   |
| 4   | Mulu Girmay           | UGR/3636/16   |
| 5   | Teumay Werashe        | UGR/8281/16   |
| 6   | Yeabsra Seyoum        | UGR/2175/16   |

## Project Workflow

1. **Data Exploration**: Inspect the four features (`Variance_Wavelet`, `Skewness_Wavelet`, `Curtosis_Wavelet`, `Image_Entropy`), check for missing values and duplicates, and plot the class balance and per-class feature distributions.
2. **Data Preparation**: Remove exact duplicate rows, make a stratified 80/20 train/test split, and standardize the features with a `StandardScaler` fitted only on the training set.
3. **Perceptron from Scratch**: Implement a step-function Perceptron with the update rule `w ← w + η(y − ŷ)x`, `b ← b + η(y − ŷ)`, and train it with learning rate 0.01 for 100 epochs, tracking mistakes per epoch.
4. **Evaluation**: Measure accuracy, precision, recall, and F1-score on the held-out test set and plot a confusion matrix. The model reaches **99.26% test accuracy** (268 of 270 correct).

## Repository Contents

| File | Description |
| --- | --- |
| `Banknote_Authentication_Perceptron.ipynb` | Main notebook: data exploration, preprocessing, Perceptron implementation, training, and evaluation |
| `data_banknote_authentication.csv` | The dataset used by the notebook |
| `requirements.txt` | Python libraries needed to run the notebook |

## Dataset

The project uses the **Banknote Authentication** dataset from [Kaggle](https://www.kaggle.com/datasets/romaneyvazov/32-dsdds), which is based on the [UCI Banknote Authentication dataset](https://archive.ics.uci.edu/dataset/267/banknote+authentication) (Volker Lohweg, DOI: 10.24432/C55P57). It is already included in this repository as `data_banknote_authentication.csv`, so you do not need to download it separately.

- **Samples:** 1,371 rows (762 in class 0, 609 in class 1)
- **Features:** `Variance_Wavelet`, `Skewness_Wavelet`, `Curtosis_Wavelet`, `Image_Entropy`, all numerical
- **Target:** `Class`, a binary label (0 or 1)

## Libraries Used

| Library | Purpose |
| --- | --- |
| `numpy` | Perceptron implementation and numerical operations |
| `pandas` | Loading and exploring the dataset |
| `matplotlib` | Plots: class balance, feature distributions, training progress, confusion matrix, decision boundary |
| `scikit-learn` | Train/test split, `StandardScaler`, evaluation metrics, and a baseline `Perceptron` for comparison |
| `ipykernel` | Runs the notebook in Jupyter or VS Code |

The exact versions are pinned in `requirements.txt`.

## How to Use This Repository

You need Python 3 (the project was developed with Python 3.14) and Git.

1. **Clone the repository**

   ```bash
   git clone https://github.com/Nati-Hab1/linear-classification.git
   cd linear-classification
   ```

2. **Create and activate a virtual environment**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Linux / macOS
   .venv\Scripts\activate         # Windows
   ```

3. **Install the required libraries**

   ```bash
   pip install -r requirements.txt
   ```

4. **Open the notebook**
   - **VS Code:** open `Banknote_Authentication_Perceptron.ipynb` and select the `.venv` interpreter as the kernel.
   - **Jupyter:** run `pip install notebook`, then `jupyter notebook`, and open `Banknote_Authentication_Perceptron.ipynb`.

5. **Run all cells from top to bottom.** Keep `data_banknote_authentication.csv` in the same folder as the notebook, because it is loaded by a relative path. A fixed random seed (42) is used, so you should get the same results (99.26% test accuracy).
