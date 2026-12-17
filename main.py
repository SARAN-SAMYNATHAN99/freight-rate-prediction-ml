# ============================================================
# FREIGHT RATE PREDICTION
# Machine Learning Engineer Assessment
# ============================================================

import os
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_DIR = "data"

TRAIN_PATH = os.path.join(DATA_DIR, "train_test.csv")
VALIDATION_PATH = os.path.join(DATA_DIR, "validation.csv")

TEMPLATE_PATH = os.path.join(
    DATA_DIR,
    "validation_predictions_template.csv"
)

DECEMBER_PATH = os.path.join(
    DATA_DIR,
    "december_chart_inputs.csv"
)

OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET = "posted_rate"

RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 60)
print("STEP 1: LOADING DATA")
print("=" * 60)

train = pd.read_csv(TRAIN_PATH)
validation = pd.read_csv(VALIDATION_PATH)
template = pd.read_csv(TEMPLATE_PATH)
december = pd.read_csv(DECEMBER_PATH)

print("Training shape:", train.shape)
print("Validation shape:", validation.shape)
print("Template shape:", template.shape)
print("December shape:", december.shape)


# ============================================================
# 3. EXPLORATORY DATA ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("STEP 2: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nTraining columns:")
print(train.columns.tolist())

print("\nMissing values:")
print(train.isnull().sum())

print("\nTarget statistics:")
print(train[TARGET].describe())

print("\nEquipment distribution:")
print(train["equipment"].value_counts())

print("\nPickup locations:", train["pickup"].nunique())

print("Delivery locations:", train["delivery"].nunique())


# ============================================================
# 4. DATA CLEANING AND FEATURE ENGINEERING
# ============================================================

print("\n" + "=" * 60)
print("STEP 3: FEATURE ENGINEERING")
print("=" * 60)


def haversine_distance(lat1, lon1, lat2, lon2):

    """
    Calculate approximate geographical distance
    between pickup and delivery coordinates.
    """

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)

    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        +
        np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    return 6371 * 2 * np.arcsin(np.sqrt(a))


def feature_engineering(df):

    df = df.copy()

    # Convert date into datetime format

    df["date"] = pd.to_datetime(df["date"])

    # Calendar features

    df["month"] = df["date"].dt.month

    df["day"] = df["date"].dt.day

    df["dayofweek"] = df["date"].dt.dayofweek

    df["dayofyear"] = df["date"].dt.dayofyear

    df["weekofyear"] = (
        df["date"].dt.isocalendar().week.astype(int)
    )

    # Time-related features

    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    df["day_sin"] = np.sin(
        2 * np.pi * df["dayofweek"] / 7
    )

    df["day_cos"] = np.cos(
        2 * np.pi * df["dayofweek"] / 7
    )

    # Route feature

    df["route"] = (
        df["pickup"].astype(str)
        + "_TO_"
        + df["delivery"].astype(str)
    )

    # Invalid weights are treated as missing

    df.loc[df["weight"] <= 0, "weight"] = np.nan

    # Geographical distance

    df["geo_distance"] = haversine_distance(
        df["pickup_lat"],
        df["pickup_lon"],
        df["delivery_lat"],
        df["delivery_lon"]
    )

    # Distance ratio

    df["distance_ratio"] = (
        df["distance"] /
        df["geo_distance"].clip(lower=1)
    )

    # Missing weights will be handled by CatBoost.

    return df


# Apply feature engineering

train = feature_engineering(train)

validation = feature_engineering(validation)


# ============================================================
# 5. PREPARE DECEMBER DATA
# ============================================================

print("\n" + "=" * 60)
print("STEP 4: PREPARING DECEMBER DATA")
print("=" * 60)


# December data does not contain coordinates.
# Obtain city coordinates from the training dataset.

pickup_coordinates = train[
    ["pickup", "pickup_lat", "pickup_lon"]
].rename(
    columns={
        "pickup": "city",
        "pickup_lat": "lat",
        "pickup_lon": "lon"
    }
)

delivery_coordinates = train[
    ["delivery", "delivery_lat", "delivery_lon"]
].rename(
    columns={
        "delivery": "city",
        "delivery_lat": "lat",
        "delivery_lon": "lon"
    }
)

city_coordinates = pd.concat(
    [pickup_coordinates, delivery_coordinates]
).drop_duplicates(subset="city")

coordinate_map = city_coordinates.set_index("city")

december = december.copy()

december["pickup_lat"] = december["pickup"].map(
    coordinate_map["lat"]
)

december["pickup_lon"] = december["pickup"].map(
    coordinate_map["lon"]
)

december["delivery_lat"] = december["delivery"].map(
    coordinate_map["lat"]
)

december["delivery_lon"] = december["delivery"].map(
    coordinate_map["lon"]
)

coordinate_columns = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon"
]

if december[coordinate_columns].isnull().any().any():
    raise ValueError(
        "Unable to find coordinates for a December city."
    )

december = feature_engineering(december)


# ============================================================
# 6. SELECT FEATURES
# ============================================================

print("\n" + "=" * 60)
print("STEP 5: SELECTING FEATURES")
print("=" * 60)


# We deliberately exclude market_index and quote_signal.
# They are unavailable in the December input dataset.

FEATURES = [

    "pickup",
    "delivery",
    "equipment",
    "route",

    "pickup_lat",
    "pickup_lon",

    "delivery_lat",
    "delivery_lon",

    "distance",
    "weight",

    "geo_distance",
    "distance_ratio",

    "month",
    "day",
    "dayofweek",
    "dayofyear",
    "weekofyear",

    "month_sin",
    "month_cos",

    "day_sin",
    "day_cos"

]

CATEGORICAL_FEATURES = [

    "pickup",
    "delivery",
    "equipment",
    "route"

]

X = train[FEATURES]

y = train[TARGET]

X_december = december[FEATURES]


# ============================================================
# 7. TIME-BASED TRAINING AND VALIDATION SPLIT
# ============================================================

print("\n" + "=" * 60)
print("STEP 6: TIME-BASED SPLITTING")
print("=" * 60)


# January-August: Training
# September-October: Internal validation

split_date = pd.Timestamp("2025-09-01")

training_mask = train["date"] < split_date

validation_mask = train["date"] >= split_date

X_train = X.loc[training_mask]

y_train = y.loc[training_mask]

X_val = X.loc[validation_mask]

y_val = y.loc[validation_mask]

print("Training rows:", len(X_train))

print("Validation rows:", len(X_val))

print(
    "Training period:",
    train.loc[training_mask, "date"].min(),
    "to",
    train.loc[training_mask, "date"].max()
)

print(
    "Validation period:",
    train.loc[validation_mask, "date"].min(),
    "to",
    train.loc[validation_mask, "date"].max()
)


# ============================================================
# 8. TRAIN CATBOOST MODEL
# ============================================================

print("\n" + "=" * 60)
print("STEP 7: TRAINING CATBOOST MODEL")
print("=" * 60)


model = CatBoostRegressor(

    iterations=2500,

    learning_rate=0.04,

    depth=8,

    loss_function="RMSE",

    eval_metric="RMSE",

    l2_leaf_reg=5,

    random_seed=RANDOM_STATE,

    verbose=200,

    allow_writing_files=False

)


model.fit(

    X_train,

    y_train,

    cat_features=CATEGORICAL_FEATURES,

    eval_set=(X_val, y_val),

    early_stopping_rounds=150,

    use_best_model=True

)


# ============================================================
# 9. MODEL EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("STEP 8: MODEL EVALUATION")
print("=" * 60)


val_predictions = model.predict(X_val)

val_predictions = np.maximum(val_predictions, 0.01)

mae = mean_absolute_error(
    y_val,
    val_predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_val,
        val_predictions
    )
)

r2 = r2_score(
    y_val,
    val_predictions
)

print("\nVALIDATION RESULTS")

print(f"MAE  : {mae:.4f}")

print(f"RMSE : {rmse:.4f}")

print(f"R2   : {r2:.4f}")


# ============================================================
# 10. TRAIN FINAL MODEL
# ============================================================

print("\n" + "=" * 60)
print("STEP 9: TRAINING FINAL MODEL")
print("=" * 60)


best_iterations = model.get_best_iteration()

final_iterations = max(
    300,
    best_iterations + 1
)

print("Selected iterations:", final_iterations)


final_model = CatBoostRegressor(

    iterations=final_iterations,

    learning_rate=0.04,

    depth=8,

    loss_function="RMSE",

    l2_leaf_reg=5,

    random_seed=RANDOM_STATE,

    verbose=200,

    allow_writing_files=False

)


final_model.fit(

    X,

    y,

    cat_features=CATEGORICAL_FEATURES

)


# Save trained model

final_model.save_model(
    os.path.join(OUTPUT_DIR, "freight_model.cbm")
)


# ============================================================
# 11. GENERATE FINAL VALIDATION PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("STEP 10: GENERATING FINAL PREDICTIONS")
print("=" * 60)


validation_features = validation[FEATURES]

final_predictions = final_model.predict(
    validation_features
)

final_predictions = np.maximum(
    final_predictions,
    0.01
)


# Preserve the original template and its load_id order.

template["predicted_rate"] = template["load_id"].map(
    dict(
        zip(
            validation["load_id"],
            final_predictions
        )
    )
)

if template["predicted_rate"].isnull().any():

    raise ValueError(
        "Some validation IDs are missing predictions."
    )


# Required output format

final_output = template[
    ["load_id", "predicted_rate"]
]

final_output.to_csv(
    "validation_predictions.csv",
    index=False
)

print(
    "Created validation_predictions.csv"
)

print(
    "Prediction rows:",
    len(final_output)
)


# ============================================================
# 12. GENERATE DECEMBER PREDICTIONS
# ============================================================

print("\n" + "=" * 60)
print("STEP 11: DECEMBER PREDICTIONS")
print("=" * 60)


december_predictions = final_model.predict(
    X_december
)

december["predicted_rate"] = np.maximum(
    december_predictions,
    0.01
)

# Save completed December input file.

december_output = december[
    [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate"
    ]
]

december_output.to_csv(
    DECEMBER_PATH,
    index=False
)

print(
    "December predictions generated:",
    len(december_output)
)


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 60)
print("STEP 12: FEATURE IMPORTANCE")
print("=" * 60)


importance = pd.DataFrame({

    "Feature": FEATURES,

    "Importance": final_model.get_feature_importance()

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance.to_string(index=False))

importance.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_importance.csv"
    ),
    index=False
)


# ============================================================
# 14. COMPLETED
# ============================================================

print("\n" + "=" * 60)

print("FREIGHT RATE PREDICTION COMPLETED")

print("=" * 60)

print("\nGenerated files:")

print("1. validation_predictions.csv")

print("2. data/december_chart_inputs.csv")

print("3. outputs/freight_model.cbm")

print("4. outputs/feature_importance.csv")

print("\nNext: Run score.py to validate the submission.")

print("=" * 60)