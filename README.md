# Diabetes_Progression_Prediction_ANN

This repository contains the Jupyter Notebook for the **Deep Learning Module End Assessment**, focused on predicting patient `disease_progression` using an Artificial Neural Network (ANN) built with PyTorch on scikit-learn's Diabetes dataset.

## Dataset Overview
- **Source:** `sklearn.datasets.load_diabetes()`
- **Size:** `442` samples, `10` input features (`age`, `sex`, `bmi`, `bp`, `s1`–`s6`), and `1` continuous target (`disease_progression`)
- **Missing Values:** `0` missing values across features and target

## Workflow in the Notebook
1. **Loading and Preprocessing:** Loaded the dataset, checked for missing values, split into `353` training and `89` testing samples (`80/20` split, `random_state=42`), and standardized features using `StandardScaler` fit on the training split.
2. **Exploratory Data Analysis (EDA):** Checked summary statistics (`mean = 152.133`, `std = 77.093`, `min = 25.0`, `median = 140.5`, `max = 346.0` for the target), correlation values (`bmi` at `0.5865` and `s5` at `0.5659` as top positive correlations; `s3` at `-0.3948` as negative correlation), and plotted distributions, feature correlations, and scatter plots.
3. **Building the ANN Model:** Created `DiabetesANN` in PyTorch (`385` trainable parameters) with `10` inputs, a `32`-unit hidden layer with `ReLU`, and a single linear output unit.
4. **Training the ANN Model:** Trained on `cpu` using `DataLoader` (`batch_size=32`), `MSELoss`, and `Adam` (`lr=0.01`) for `200` epochs, reducing training MSE from `29466.3974` to `2564.0486`.
5. **Evaluating the Model:** Evaluated the baseline ANN on the test set, getting a Test MSE of `2649.4689` and an $R^2$ score of `0.4999`.
6. **Improving the Model:** Built `ImprovedDiabetesANN` with two hidden layers (`64` and `32` units), `ReLU`, `Dropout(0.2)`, `Adam` (`lr=0.003`), and `300` epochs. Training MSE reached `2561.7083`, while test evaluation gave an MSE of `2664.4044` and an $R^2$ score of `0.4971`—showing that on a smaller `442`-row dataset, the simpler baseline model still performed slightly better on unseen test data.

## Tech Stack
- Python
- PyTorch
- NumPy, Pandas, Scikit
