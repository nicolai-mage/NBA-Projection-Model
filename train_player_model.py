from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
import joblib

DATA_DIR = Path("data")
PLAYER_FEAT = DATA_DIR / "player_features_all.csv"
MODEL_FILE = DATA_DIR / "player_prop_model_xgb.joblib"

def load_dataset():
    df = pd.read_csv(PLAYER_FEAT)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df.sort_values("GAME_DATE", inplace=True)

    # Targets we want to predict
    target_cols = ["PTS", "REB", "AST", "FG3M"]

    # Base features (context + team/opponent strength)
    base_features = [
        "HOME",
        "MIN_float",
        "REST_DAYS",
        "TEAM_PTS_FOR_avg_last5",
        "TEAM_PTS_AGAINST_avg_last5",
        "OPP_PTS_FOR_avg_last5",
        "OPP_PTS_AGAINST_avg_last5",
        "CLOSE_TOTAL",
        "CLOSE_SPREAD_HOME",
        "TEAM_IMPLIED",
        "OPP_IMPLIED",
        "PACE_VEGAS",
    ]

    # All rolling features like PTS_avg_last3, REB_avg_last10, etc.
    rolling_features = [c for c in df.columns if "avg_last" in c]

    feature_cols = [f for f in base_features if f in df.columns] + rolling_features

    # Clean REST_DAYS just in case
    df["REST_DAYS"] = df["REST_DAYS"].fillna(df["REST_DAYS"].median())

    X = df[feature_cols]
    Y = df[target_cols]

    return df, X, Y, feature_cols, target_cols

def time_split(df, X, Y, test_size=0.2):
    """
    Time-based split: earliest ~80% for train, last ~20% for test.
    """
    n = len(df)
    test_n = int(n * test_size)
    train_n = n - test_n

    X_train = X.iloc[:train_n]
    Y_train = Y.iloc[:train_n]
    X_test = X.iloc[train_n:]
    Y_test = Y.iloc[train_n:]

    return X_train, Y_train, X_test, Y_test

def main():
    df, X, Y, feature_cols, target_cols = load_dataset()
    X_train_df, Y_train_df, X_test_df, Y_test_df = time_split(df, X, Y, test_size=0.2)

    # 🔹 Convert to NumPy arrays to avoid pandas/XGBoost dtype issues
    X_train = X_train_df.to_numpy()
    Y_train = Y_train_df.to_numpy()
    X_test = X_test_df.to_numpy()
    Y_test = Y_test_df.to_numpy()

    # XGBoost base model
    base_model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        n_estimators=400,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        max_depth=6,
        random_state=42,
        n_jobs=-1
    )

    model = MultiOutputRegressor(base_model)
    
        # === RECENCY WEIGHTING ===
    # Newer games get more weight. Use GAME_DATE from df (full dataframe)
    train_dates = df.iloc[:len(X_train_df)]["GAME_DATE"].view("int64")
    t_min = train_dates.min()
    t_max = train_dates.max()

    # Normalize [0,1]
    age_norm = (train_dates - t_min) / (t_max - t_min + 1)

    # Weight from 0.5 (oldest) → 2.0 (newest)
    sample_weight = 0.8 + 0.4 * age_norm

    print("Training model...")
    model.fit(X_train, Y_train, sample_weight=sample_weight)

    print("Evaluating on test set...")
    Y_pred = model.predict(X_test)
    mae = mean_absolute_error(Y_test, Y_pred, multioutput="raw_values")

    print("\nTest MAE (average absolute error per stat):")
    for col, e in zip(target_cols, mae):
        print(f"  {col}: {e:.2f}")

    # Residual std (sigma) per stat for probability modeling
    residuals = Y_test - Y_pred
    sigma = residuals.std(axis=0)

    print("\nEstimated residual std (sigma) per stat:")
    for col, s in zip(target_cols, sigma):
        print(f"  {col}: {s:.2f}")

    bundle = {
        "model": model,
        "feature_cols": feature_cols,
        "target_cols": target_cols,
        "sigma": sigma
    }
    joblib.dump(bundle, MODEL_FILE)
    print("\nSaved model to", MODEL_FILE)

if __name__ == "__main__":
    main()