import json

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = "data/house_data_clean.csv"
PREPROCESSOR_PATH = "ann_preprocessor.pkl"
MODEL_PATH = "house_price_ann.keras"
LOCATIONS_PATH = "locations.pkl"
METADATA_PATH = "ann_metadata.json"


def main():
    df = pd.read_csv(DATA_PATH)

    X = df[["area", "bedrooms", "bathrooms", "location"]]
    y = np.log1p(df["price"].astype(float))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    numeric_features = ["area", "bedrooms", "bathrooms"]
    categorical_features = ["location"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train_processed.shape[1],)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.10),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train_processed,
        y_train,
        validation_split=0.20,
        epochs=200,
        batch_size=32,
        callbacks=[early_stopping],
        verbose=1,
    )

    predicted_log = model.predict(X_test_processed, verbose=0).reshape(-1)
    predicted = np.expm1(predicted_log)
    actual = np.expm1(y_test.to_numpy())

    mae = mean_absolute_error(actual, predicted)
    rmse = mean_squared_error(actual, predicted) ** 0.5
    r2 = r2_score(actual, predicted)

    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(sorted(df["location"].unique()), LOCATIONS_PATH)
    model.save(MODEL_PATH)

    metadata = {
        "epochs_completed": len(history.history["loss"]),
        "mae_in_rupees": float(mae),
        "rmse_in_rupees": float(rmse),
        "r2": float(r2),
        "input_features": ["area", "bedrooms", "bathrooms", "location"],
        "target": "log1p(price)",
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print("ANN training completed")
    print(f"Epochs completed: {metadata['epochs_completed']}")
    print(f"MAE: ₹{mae:,.0f}")
    print(f"RMSE: ₹{rmse:,.0f}")
    print(f"R2: {r2:.4f}")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved preprocessing to {PREPROCESSOR_PATH}")


if __name__ == "__main__":
    main()
