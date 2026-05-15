from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_DIR = Path("data")
PLAYER_FEAT = DATA_DIR / "player_features_all.csv"
MODEL_FILE = DATA_DIR / "player_prop_model_xgb.joblib"

def load_data_and_model():
    df = pd.read_csv(PLAYER_FEAT)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    bundle = joblib.load(MODEL_FILE)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    target_cols = bundle["target_cols"]

    # Same split logic as train_player_model: sort by date, last 20% as test
    df_sorted = df.sort_values("GAME_DATE").reset_index(drop=True)
    n = len(df_sorted)
    train_n = int(n * 0.8)

    df_test = df_sorted.iloc[train_n:].copy()
    X_test = df_test[feature_cols].to_numpy()
    Y_test = df_test[target_cols].to_numpy()

    return df_test, X_test, Y_test, model, target_cols

def main():
    df_test, X_test, Y_test, model, target_cols = load_data_and_model()

    Y_pred = model.predict(X_test)

    print("=== Overall test set accuracy ===")
    for i, stat in enumerate(target_cols):
        y_true = Y_test[:, i]
        y_pred = Y_pred[:, i]
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = mse ** 0.5
        bias = float(np.mean(y_pred - y_true))
        print(f"{stat}: MAE={mae:.2f}, RMSE={rmse:.2f}, Bias={bias:+.2f}")

    # Add some basic breakdowns
    df_eval = df_test[["GAME_DATE", "PLAYER_NAME", "TEAM", "OPP_TEAM", "MIN_float"]].copy()
    for i, stat in enumerate(target_cols):
        df_eval[f"{stat}_true"] = Y_test[:, i]
        df_eval[f"{stat}_pred"] = Y_pred[:, i]
        df_eval[f"{stat}_err"] = df_eval[f"{stat}_pred"] - df_eval[f"{stat}_true"]

    # Example: error by minutes bucket
    df_eval["MIN_BUCKET"] = pd.cut(
        df_eval["MIN_float"],
        bins=[0, 15, 25, 35, 60],
        labels=["0–15", "15–25", "25–35", "35+"]
    )

    print("\n=== Error by minutes bucket (PTS) ===")
    print(
        df_eval.groupby("MIN_BUCKET")["PTS_err"]
        .agg(["count", "mean", "std"])
        .round(2)
    )

    # You can save this to CSV to inspect in Excel
    out_path = DATA_DIR / "model_eval_test_games.csv"
    df_eval.to_csv(out_path, index=False)
    print("\nSaved per-game eval to", out_path)


if __name__ == "__main__":
    main()
