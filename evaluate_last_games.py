import pandas as pd
from datetime import datetime, timedelta
from predict_player_props import (
    load_prediction_context,
    load_latest_row_for_player,
    project_player_from_latest
)
from pathlib import Path

DATA_DIR = Path("data")
PLAYER_FEAT = DATA_DIR / "player_features_all.csv"

def main():
    # Load full dataset
    df = pd.read_csv(PLAYER_FEAT)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    # Determine last night (yesterday)
    today = datetime.now().date()
    yesterday = today - timedelta(days=1)

    print(f"Evaluating model accuracy on games played: {yesterday}")

    df_yest = df[df["GAME_DATE"].dt.date == yesterday].copy()

    if df_yest.empty:
        print("No games found for yesterday. Try changing the date or confirm data update.")
        return

    # Load model context
    ctx = load_prediction_context()

    rows = []

    for _, row in df_yest.iterrows():
        player_name = row["PLAYER_NAME"]
        actual_pts = row["PTS"]
        actual_reb = row["REB"]
        actual_ast = row["AST"]
        actual_3pm = row["FG3M"]

        # Use historical row itself as "latest" for projection
        # Because load_latest_row_for_player will return this exact game as latest
        latest = row

        # No injuries for historical eval
        out = []

        # Run model projection (model + archetypes + blends)
        blended_proj, sigma_map, meta = project_player_from_latest(latest, out, ctx)

        rows.append({
            "PLAYER": player_name,
            "TEAM": row["TEAM"],
            "OPP": row["OPP_TEAM"],
            "PTS_true": actual_pts,
            "PTS_pred": blended_proj["PTS"],
            "PTS_err": blended_proj["PTS"] - actual_pts,
            "REB_true": actual_reb,
            "REB_pred": blended_proj["REB"],
            "REB_err": blended_proj["REB"] - actual_reb,
            "AST_true": actual_ast,
            "AST_pred": blended_proj["AST"],
            "AST_err": blended_proj["AST"] - actual_ast,
            "FG3M_true": actual_3pm,
            "FG3M_pred": blended_proj["FG3M"],
            "FG3M_err": blended_proj["FG3M"] - actual_3pm,
        })

    df_eval = pd.DataFrame(rows)

    print("\n=== Results for Last Night's Games ===")
    for stat in ["PTS", "REB", "AST", "FG3M"]:
        mae = (df_eval[f"{stat}_err"].abs().mean())
        bias = df_eval[f"{stat}_err"].mean()
        print(f"{stat}: MAE={mae:.2f}, Bias={bias:+.2f}")

    out_path = DATA_DIR / f"model_eval_last_{yesterday}.csv"
    df_eval.to_csv(out_path, index=False)
    print(f"\nSaved detailed per-player eval to:\n{out_path}")


if __name__ == "__main__":
    main()