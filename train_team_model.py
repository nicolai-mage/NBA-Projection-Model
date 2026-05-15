from pathlib import Path
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error
import joblib

DATA_DIR = Path("data")
TEAM_FEAT = DATA_DIR / "team_features_all.csv"
GAME_ODDS = DATA_DIR / "game_odds.csv"
MODEL_FILE = DATA_DIR / "team_model_xgb.joblib"

def load_dataset():
    df = pd.read_csv(TEAM_FEAT)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    # You may need to adjust these column names depending on your team_features_all.csv
    # Assume it has TEAM_PTS and OPP_PTS or similar
    if "PTS" in df.columns:
        df["TEAM_PTS"] = df["PTS"]
    if "OPP_PTS" in df.columns:
        df["OPP_PTS"] = df["OPP_PTS"]

    df["MARGIN"] = df["TEAM_PTS"] - df["OPP_PTS"]

    # Merge Vegas totals/spreads if available
    if GAME_ODDS.exists():
        odds = pd.read_csv(GAME_ODDS)
        odds["GAME_DATE"] = pd.to_datetime(odds["GAME_DATE"]).dt.date

        home_rows = odds.rename(columns={
            "HOME_TEAM": "TEAM",
            "AWAY_TEAM": "OPP_TEAM",
        })[["GAME_DATE", "TEAM", "OPP_TEAM", "CLOSE_TOTAL", "CLOSE_SPREAD_HOME"]]

        away_rows = odds.rename(columns={
            "AWAY_TEAM": "TEAM",
            "HOME_TEAM": "OPP_TEAM",
        }).copy()
        away_rows["CLOSE_SPREAD_HOME"] = -away_rows["CLOSE_SPREAD_HOME"]
        away_rows = away_rows[["GAME_DATE", "TEAM", "OPP_TEAM", "CLOSE_TOTAL", "CLOSE_SPREAD_HOME"]]

        vegas_team = pd.concat([home_rows, away_rows], ignore_index=True)
        df["GAME_DATE_ONLY"] = df["GAME_DATE"].dt.date

        df = df.merge(
            vegas_team,
            left_on=["GAME_DATE_ONLY", "TEAM", "OPP_TEAM"],
            right_on=["GAME_DATE", "TEAM", "OPP_TEAM"],
            how="left",
        )
        df.drop(columns=["GAME_DATE_ONLY", "GAME_DATE_y"], inplace=True, errors="ignore")
        df.rename(columns={"GAME_DATE_x": "GAME_DATE"}, inplace=True)

    target_cols = ["TEAM_PTS", "MARGIN"]

    # Simple feature set: adjust this to match your team_features_all columns
    base_features = [
        "HOME",
        "TEAM_PTS_FOR_avg_last5",
        "TEAM_PTS_AGAINST_avg_last5",
        "OPP_PTS_FOR_avg_last5",
        "OPP_PTS_AGAINST_avg_last5",
        "CLOSE_TOTAL",
        "CLOSE_SPREAD_HOME",
    ]
    feature_cols = [c for c in base_features if c in df.columns]

    df = df.dropna(subset=feature_cols + target_cols)
    df = df.sort_values("GAME_DATE").reset_index(drop=True)

    n = len(df)
    n_train = int(n * 0.8)

    X = df[feature_cols].to_numpy()
    Y = df[target_cols].to_numpy()

    X_train, X_test = X[:n_train], X[n_train:]
    Y_train, Y_test = Y[:n_train], Y[n_train:]

    return X_train, Y_train, X_test, Y_test, feature_cols, target_cols

def main():
    X_train, Y_train, X_test, Y_test, feature_cols, target_cols = load_dataset()

    base_model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        n_estimators=400,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
    )
    model = MultiOutputRegressor(base_model)

    model.fit(X_train, Y_train)

    Y_pred = model.predict(X_test)
    mae = mean_absolute_error(Y_test, Y_pred, multioutput="raw_values")
    print("MAE by target:")
    for col, m in zip(target_cols, mae):
        print(f"  {col}: {m:.2f}")

    bundle = {
        "model": model,
        "feature_cols": feature_cols,
        "target_cols": target_cols,
    }
    joblib.dump(bundle, MODEL_FILE)
    print("Saved team model to", MODEL_FILE)

if __name__ == "__main__":
    main()