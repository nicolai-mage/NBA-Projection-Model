"""
Compare last night's actual stats vs model projections.
Outputs:
  - MAE/Bias for last-night only
  - Per-player errors in a CSV
"""

import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

from predict_player_props import (
    load_prediction_context,
    project_player_from_latest,
)

DATA_DIR = Path("data")
PLAYER_FEAT = DATA_DIR / "player_features_all.csv"

def main():
    # Load model context
    ctx = load_prediction_context()

    # Load feature data
    df = pd.read_csv(PLAYER_FEAT)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    # Determine last night's date (games completed yesterday)
    today = datetime.now().date()
    target_date = today - timedelta(days=1)

    print(f"Evaluating model vs actual for: {target_date}")

    # Filter to yesterday's games only
    df_last = df[df["GAME_DATE"].dt.date == target_date].copy()

    if df_last.empty:
        print("No games found for last night. Confirm data update or adjust date.")
        return

    rows = []

    for _, row in df_last.iterrows():
        player = row["PLAYER_NAME"]
        actual = {
            "PTS": row["PTS"],
            "REB": row["REB"],
            "AST": row["AST"],
            "FG3M": row["FG3M"],
        }

        # Use this row itself as "latest data" input
        latest = row
        out = []  # no injuries for historical evaluation

        # projection via full-stack (model + archetypes + similar players + on/off)
        blended_proj, sigma_map, meta = project_player_from_latest(latest, out, ctx)

        rows.append({
            "PLAYER": player,
            "TEAM": row["TEAM"],
            "OPP": row["OPP_TEAM"],
            "PTS_true": actual["PTS"],
            "PTS_pred": blended_proj["PTS"],
            "PTS_err": blended_proj["PTS"] - actual["PTS"],
            "REB_true": actual["REB"],
            "REB_pred": blended_proj["REB"],
            "REB_err": blended_proj["REB"] - actual["REB"],
            "AST_true": actual["AST"],
            "AST_pred": blended_proj["AST"],
            "AST_err": blended_proj["AST"] - actual["AST"],
            "FG3M_true": actual["FG3M"],
            "FG3M_pred": blended_proj["FG3M"],
            "FG3M_err": blended_proj["FG3M"] - actual["FG3M"],
        })

    df_eval = pd.DataFrame(rows)

    print("\n=== Last Night Accuracy ===")
    for stat in ["PTS", "REB", "AST", "FG3M"]:
        mae = df_eval[f"{stat}_err"].abs().mean()
        bias = df_eval[f"{stat}_err"].mean()
        print(f"{stat}: MAE={mae:.2f}, Bias={bias:+.2f}")

    out_path = DATA_DIR / f"model_eval_last_{target_date}.csv"
    df_eval.to_csv(out_path, index=False)
    print(f"\nSaved full report to:\n  {out_path}")


if __name__ == "__main__":
    main()