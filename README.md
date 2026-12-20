# Banknote Authentication Using the Perceptron Algorithm

Assignment 2 (Linear Classification Methods). A Perceptron written from scratch in NumPy predicts the binary class of a banknote specimen from four wavelet-based image features in the UCI Banknote Authentication dataset (`data_banknote_authentication.csv`).

## Project Workflow

1. **Data Exploration**: Inspect the four features (`Variance_Wavelet`, `Skewness_Wavelet`, `Curtosis_Wavelet`, `Image_Entropy`), check for missing values and duplicates, and plot the class balance and per-class feature distributions.
2. **Data Preparation**: Remove exact duplicate rows, make a stratified 80/20 train/test split, and standardize the features with a `StandardScaler` fitted only on the training set.
3. **Perceptron from Scratch**: Implement a step-function Perceptron with the update rule `w ← w + η(y − ŷ)x`, `b ← b + η(y − ŷ)`, and train it with learning rate 0.01 for 100 epochs, tracking mistakes per epoch.
4. **Evaluation**: Measure accuracy, precision, recall, and F1-score on the held-out test set and plot a confusion matrix. The model reaches **99.26% test accuracy** (268 of 270 correct).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open and run `Banknote_Authentication_Perceptron.ipynb` in Jupyter or VS Code.

## Team Members

| No. | Name                  | University ID |
| --- | --------------------- | ------------- |
| 1   | Anania Girma          | UGR/1373/16   |
| 2   | Nathnael Habteselassie | UGR/5666/16   |
| 3   | Mihret Tena           | UGR/4204/16   |
| 4   | Mulu Girmay           | UGR/3636/16   |
| 5   | Teumay Werashe        | UGR/8281/16   |
| 6   | Yeabsra Seyoum        | UGR/2175/16   |
