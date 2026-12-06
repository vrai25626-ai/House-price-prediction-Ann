# Bengaluru House Price Prediction using ANN

A supervised machine-learning web application that predicts residential property prices in Bengaluru using a feed-forward Artificial Neural Network (ANN). The project uses TensorFlow/Keras for training, Scikit-learn for preprocessing, Pandas for data processing, and Streamlit for the prediction interface.

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16.2-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/) [![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> The application predicts an estimated property price from area, bedrooms, bathrooms, and Bengaluru location. It is a regression ANN, not RNN, CNN, or a Generative AI model.

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Model Information](#model-information)
- [Dataset](#dataset)
- [Data Preprocessing](#data-preprocessing)
- [Training Pipeline](#training-pipeline)
- [Model Performance](#model-performance)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Generate the Clean Dataset](#generate-the-clean-dataset)
- [Train the ANN](#train-the-ann)
- [Run the Streamlit App](#run-the-streamlit-app)
- [How Prediction Works](#how-prediction-works)
- [ANN versus Other Models](#ann-versus-other-models)
- [Troubleshooting](#troubleshooting)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Presentation Summary](#presentation-summary)
- [License](#license)

## Project Overview

The system estimates Bengaluru residential property prices using historical property data. A user enters:

- Property area in square feet
- Number of bedrooms
- Number of bathrooms
- Bengaluru location

The trained ANN calculates a log-transformed price and the application converts it back to Indian rupees before displaying the result.

This project demonstrates data cleaning, feature engineering, ANN regression, epoch-based training, model serialization, and Streamlit deployment.

## Features

- Bengaluru location dropdown
- Area, bedroom, and bathroom inputs
- Numeric standardization
- Location one-hot encoding
- TensorFlow/Keras ANN prediction
- Logarithmic price conversion
- Indian rupee formatting
- Responsive Streamlit interface
- Cached model and preprocessor loading
- Model architecture information panel
- Property detail and prediction panel
- Saved test metrics and model metadata

## Model Information

This is a **feed-forward Artificial Neural Network (ANN)** for supervised regression. It is also called a **Multilayer Perceptron (MLP)**.

```text
Input features
    |
    +-- Standardized area, bedrooms, bathrooms
    +-- One-hot encoded Bengaluru location
    |
Dense layer: 128 neurons, ReLU
    |
Dropout: 10%
    |
Dense layer: 64 neurons, ReLU
    |
Dense output layer: 1 neuron, linear
    |
Predicted log(price)
```

| Parameter | Value |
|---|---:|
| Hidden layers | 2 |
| Hidden neurons | 128, 64 |
| Output neurons | 1 |
| Hidden activation | ReLU |
| Output activation | Linear |
| Dropout | 10% |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Mean Squared Error |
| Training metric | Mean Absolute Error |
| Batch size | 32 |
| Maximum epochs | 200 |
| Validation split | 20% |
| Early-stopping patience | 15 |
| Random seed | 42 |

| File | Purpose |
|---|---|
| `house_price_ann.keras` | Trained Keras ANN |
| `ann_preprocessor.pkl` | Scaler and one-hot encoder pipeline |
| `locations.pkl` | Available Bengaluru locations |
| `ann_metadata.json` | Epoch count and test metrics |

## Dataset

The project uses the **Bengaluru House Price Data** dataset:

- Kaggle: <https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data>
- License: CC0-1.0
- Location: Bengaluru, Karnataka, India
- Raw records: 13,320
- Cleaned records: 13,106
- Cleaned locations: 251

The original price column represents lakhs of Indian rupees.

| Raw field | Engineered field | Description |
|---|---|---|
| `total_sqft` | `area` | Property area in square feet |
| `size` | `bedrooms` | Extracted BHK or bedroom count |
| `bath` | `bathrooms` | Bathroom count |
| `location` | `location` | Cleaned location name |
| `price` | `price` | Converted to rupees |

## Data Preprocessing

`feature_engineering.py` performs the following transformations:

### Bedroom extraction

```text
2 BHK       -> 2 bedrooms
4 Bedroom   -> 4 bedrooms
```

### Square-foot conversion

```text
1440       -> 1440
1200-1500  -> 1350
```

Unsupported unit strings are removed.

### Location cleaning

- Converted to lowercase
- Trimmed
- Cleaned of unsupported punctuation
- Extra spaces removed
- Rare locations replaced with `other`

A location is retained when it appears at least 10 times.

### Price conversion

```text
1 lakh = 100,000 rupees
price_in_rupees = price_in_lakhs × 100,000
```

### Outlier filtering

The clean pipeline retains properties where:

- Area is between 300 and 10,000 sq ft
- Bedrooms are from 1 to 10
- Bathrooms are from 1 to bedrooms + 2
- Price is from ₹10 lakh to ₹10 crore
- Required values are not missing

### ANN preprocessing

- Numeric median imputation
- Numeric standard scaling
- Location most-frequent imputation
- Location one-hot encoding
- Unknown-category handling

## Training Pipeline

```text
Raw CSV
  |
  v
Feature engineering
  |
  v
Clean training CSV
  |
  v
Train/test split: 80% / 20%
  |
  v
Scaling + one-hot encoding
  |
  v
log1p(price) target transformation
  |
  v
Keras ANN training
  |
  v
expm1(prediction) target conversion
  |
  v
Evaluate: MAE, RMSE, R²
  |
  v
Save model and preprocessing artifacts
```

Before training:

```python
y = np.log1p(df["price"])
```

After prediction:

```python
prediction = np.expm1(log_prediction)
```

## Model Performance

The recorded test-set performance is:

| Metric | Value |
|---|---:|
| Mean Absolute Error | ₹30,31,706 |
| Root Mean Squared Error | ₹65,70,862 |
| R² Score | 0.6430 |
| Completed epochs | 92 |

- **MAE:** Average absolute difference between estimated and actual prices.
- **RMSE:** Gives additional weight to large prediction errors.
- **R²:** Approximately 64.3% of test-price variation is explained.

Retraining can produce slightly different results.

## Project Structure

```text
House price prediction/
├── main.py                  # Streamlit application
├── feature_engineering.py   # Raw-data cleaning and feature creation
├── train_ann_keras.py       # ANN training and evaluation script
├── house_price_ann.keras    # Trained TensorFlow/Keras ANN
├── ann_preprocessor.pkl     # Saved preprocessing pipeline
├── locations.pkl            # Saved valid location values
├── ann_metadata.json        # Epoch and test-metric metadata
├── requirements.txt         # Python dependencies
├── LICENSE                  # MIT license
├── README.md                # Project documentation
└── data/
    ├── Bengaluru_House_Data.csv
    └── house_data_clean.csv
```

## Requirements

- Python 3.9 or newer
- A Python virtual environment is recommended
- 8 GB RAM or more recommended
- Internet only for installation and optional dataset download

Dependencies:

```text
numpy
pandas
scikit-learn
joblib
streamlit
matplotlib
tensorflow-macos==2.16.2
```

`tensorflow-macos` is suitable for the macOS environment used during development. Windows and Linux users should use the TensorFlow CPU package supported by their Python version and operating system.

## Installation

Clone the repository:

```bash
git clone https://github.com/vrai25626-ai/House-price-prediction-Ann.git
cd House-price-prediction-Ann
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Activate it on Windows:

```bat
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Generate the Clean Dataset

Run:

```bash
python feature_engineering.py
```

This creates:

```text
data/house_data_clean.csv
```

## Train the ANN

Run:

```bash
python train_ann_keras.py
```

The script:

1. Loads `data/house_data_clean.csv`
2. Splits data into training and testing sets
3. Creates numeric and categorical pipelines
4. Applies log transformation to prices
5. Builds the ANN
6. Trains for up to 200 epochs
7. Uses early stopping
8. Evaluates the test set
9. Saves the model and preprocessing artifacts

## Run the Streamlit App

Start the application:

```bash
python -m streamlit run main.py
```

On macOS using the virtual-environment Python directly:

```bash
./.venv/bin/python -m streamlit run main.py
```

Open:

```text
http://localhost:8501
```

For a different port:

```bash
python -m streamlit run main.py --server.port 8502
```

## How Prediction Works

1. The user selects a location.
2. The user enters area, bedrooms, and bathrooms.
3. Streamlit creates a Pandas DataFrame.
4. `ann_preprocessor.pkl` scales numeric values and encodes location.
5. `house_price_ann.keras` predicts `log(price)`.
6. `np.expm1()` converts the result to rupees.
7. Streamlit displays the estimated price.

Example input:

```text
Area: 1000 sq ft
Bedrooms: 2
Bathrooms: 2
Location: 2nd Phase Judicial Layout
```

The model calculates a new ANN output; it does not copy or search for an exact dataset row.

## ANN versus Other Models

### ANN

Used in this project. It learns nonlinear relationships between property features and price.

### RNN or LSTM

Not used. RNNs are intended for ordered sequences, such as text or time-series data. Each property is an independent record.

### CNN

Not used. CNNs are primarily used for image or spatial-grid data.

### Linear Regression

A baseline that assumes a mostly linear relationship.

### Random Forest

A possible tabular baseline that averages decision-tree predictions.

### Generative AI

Not used. This project is discriminative supervised regression.

## Troubleshooting

### TensorFlow cannot be imported

Reinstall dependencies:

```bash
python -m pip install -r requirements.txt
```

### `house_price_ann.keras` is missing

Run:

```bash
python train_ann_keras.py
```

### Preprocessor or locations file is missing

Retrain the model. Training recreates:

- `ann_preprocessor.pkl`
- `locations.pkl`
- `house_price_ann.keras`
- `ann_metadata.json`

### Streamlit cannot access port 8501

```bash
python -m streamlit run main.py --server.port 8502
```

### Prediction is unexpectedly high or low

Possible causes include outlier influence, limited location data, missing property features, listing prices instead of actual sold prices, or retraining with a different split or random seed.

## Limitations

The current model:

- Covers Bengaluru only
- Uses listing data rather than guaranteed transaction prices
- Does not include property age
- Does not include exact latitude and longitude
- Does not include floor number
- Does not include furnishing level
- Does not include parking count
- Does not include amenities
- Does not include sale date or market trend
- May extrapolate poorly for unusual combinations

The R² score indicates useful learned patterns but does not guarantee individual prediction accuracy.

## Future Improvements

Possible upgrades include:

- Property age and availability date
- Latitude and longitude
- Distance to metro, school, hospital, and market
- Parking and furnishing information
- Property type and floor number
- Sale year and month
- Cross-validation
- Hyperparameter tuning
- Training and validation loss graphs
- Residual analysis
- Model confidence intervals
- MAE and RMSE per location
- Docker deployment
- REST API integration

## Presentation Summary

> This project predicts Bengaluru house prices using a feed-forward Artificial Neural Network. The raw dataset was cleaned and converted into numerical features. Numeric values were scaled and locations were one-hot encoded. The ANN has a 128-neuron hidden layer and a 64-neuron hidden layer, followed by one price output. It uses ReLU activation, Adam optimization, and Mean Squared Error loss. The trained model is deployed through Streamlit, where users enter area, bedrooms, bathrooms, and location to receive an estimated price in rupees.

## License

This project is distributed under the [MIT License](LICENSE).

The Kaggle source dataset is published under CC0-1.0. Check source and Kaggle terms before commercial redistribution or production use.