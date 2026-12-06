import re

import pandas as pd


SOURCE_PATH = "data/Bengaluru_House_Data.csv"
OUTPUT_PATH = "data/house_data_clean.csv"


def extract_bedrooms(value):
    if pd.isna(value):
        return None

    match = re.search(r"(\d+(?:\.\d+)?)", str(value))
    return float(match.group(1)) if match else None


def convert_total_sqft(value):
    if pd.isna(value):
        return None

    text = str(value).strip().lower()

    if "-" in text:
        parts = text.split("-")
        try:
            low = float(parts[0].strip())
            high = float(parts[1].strip())
            return (low + high) / 2
        except ValueError:
            return None

    try:
        number = float(text)
        return number
    except ValueError:
        return None


def clean_location(value):
    if pd.isna(value):
        return "other"

    location = re.sub(r"[^a-z0-9 ]", " ", str(value).lower())
    location = re.sub(r"\s+", " ", location).strip()
    return location if location else "other"


def engineer_features():
    df = pd.read_csv(SOURCE_PATH)

    engineered = pd.DataFrame()
    engineered["area"] = df["total_sqft"].apply(convert_total_sqft)
    engineered["bedrooms"] = df["size"].apply(extract_bedrooms)
    engineered["bathrooms"] = pd.to_numeric(df["bath"], errors="coerce")
    engineered["location"] = df["location"].apply(clean_location)
    engineered["price"] = pd.to_numeric(df["price"], errors="coerce") * 100000

    engineered = engineered.dropna(subset=["area", "bedrooms", "bathrooms", "price"])

    engineered = engineered[
        (engineered["area"] >= 300)
        & (engineered["area"] <= 10000)
        & (engineered["bedrooms"] >= 1)
        & (engineered["bedrooms"] <= 10)
        & (engineered["bathrooms"] >= 1)
        & (engineered["bathrooms"] <= engineered["bedrooms"] + 2)
        & (engineered["price"] >= 1000000)
        & (engineered["price"] <= 100000000)
    ].copy()

    location_counts = engineered["location"].value_counts()
    common_locations = location_counts[location_counts >= 10].index
    engineered["location"] = engineered["location"].where(
        engineered["location"].isin(common_locations), "other"
    )

    engineered.to_csv(OUTPUT_PATH, index=False)
    print(f"Processed {len(engineered)} rows")
    print(f"Saved to {OUTPUT_PATH}")
    print(f"Unique locations: {engineered['location'].nunique()}")

    return engineered


if __name__ == "__main__":
    engineer_features()
