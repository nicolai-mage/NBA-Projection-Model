# evaluate_yesterday.py
#
# Compare yesterday's EV board projections vs actual box score stats,
# matching by NORMALIZED PLAYER NAME and date window.
#
# Uses:
#   data/player_ev_board_YYYYMMDD.csv   (projections you bet with)
#   data/player_features_all.csv        (actual stats)
#
# Run this AFTER update_all.py each morning.

from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import re

DATA_DIR = Path("data")
PLAYER_FEAT = DATA_DIR / "player_features_all.csv"


def normalize_name(name: str) -> str:
    """
    Normalize player names so Odds API names and NBA API names match better.
    - lowercase
    - strip common suffixes (jr, sr, ii, iii, iv)
    - remove non-letters
    """
    if not isinstance(name, str):
        return ""
    s = name.strip().lower()

    # Strip common suffixes at the end
    for suf in [" jr", " sr", " ii", " iii", " iv"]:
        if s.endswith(suf):
            s = s[: -len(suf)]

    # Remove all non-letters (spaces, punctuation, etc.)
    s = re.sub(r"[^a-z]", "", s)
    return s


def main():
    # --- Figure out "yesterday" ---
    today = datetime.now().date()
    target_date = today - timedelta(days=1)
    date_tag = target_date.strftime("%Y%m%d")

    ev_path = DATA_DIR / f"player_ev_board_{date_tag}.csv"
    if not ev_path.exists():
        print(f"No EV board found at {ev_path}")
        print("Make sure you ran build_player_ev_board.py on that date.")
        return

    print(f"Evaluating EV board projections for games on {target_date}")
    print(f"Using EV board file: {ev_path}")

    # --- Load EV board (yesterday's projections) ---
    ev = pd.read_csv(ev_path)

    # Convert commence_time (UTC) -> US/Eastern local date
    ev["COMMENCE_EAST"] = (
        pd.to_datetime(ev["commence_time"], utc=True)
        .dt.tz_convert("US/Eastern")
    )
    ev["EV_LOCAL_DATE"] = ev["COMMENCE_EAST"].dt.date

    # We'll keep only EV rows whose local date is within +/- 1 day of target_date
    # (just in case of small mismatches)
    ev = ev[
        (ev["EV_LOCAL_DATE"] >= target_date - timedelta(days=1)) &
        (ev["EV_LOCAL_DATE"] <= target_date + timedelta(days=1))
    ].copy()

    if ev.empty:
        print(f"No EV rows found with EV_LOCAL_DATE near {target_date}.")
        return

    # Normalize EV player names
    ev["player_norm"] = ev["player"].apply(normalize_name)

    # Give each EV row a unique id so we can de-duplicate after merging
    ev = ev.reset_index().rename(columns={"index": "ev_row_id"})

    # --- Load actual stats from player_features_all ---
    df = pd.read_csv(PLAYER_FEAT)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"]).dt.date

    # Only consider games within +/- 1 day of target_date
    df_day = df[
        (df["GAME_DATE"] >= target_date - timedelta(days=1)) &
        (df["GAME_DATE"] <= target_date + timedelta(days=1))
    ].copy()

    if df_day.empty:
        print(f"No player_features rows found near GAME_DATE={target_date}.")
        print("Did you run update_all.py after those games finished?")
        return

    # Normalize actual player names
    df_day["player_norm"] = df_day["PLAYER_NAME"].apply(normalize_name)

    # --- Merge EV board with actuals on normalized player name only ---
    merged = ev.merge(
    df_day,
    on="player_norm",
    how="left",
    suffixes=("_ev", "_act"),
    indicator=True,
    )

    # Fix datetime types after merge
    merged["GAME_DATE"] = pd.to_datetime(merged["GAME_DATE"], errors="coerce")
    merged["EV_LOCAL_DATE"] = pd.to_datetime(merged["EV_LOCAL_DATE"], errors="coerce")

    # Compute date difference safely
    merged["DATE_DIFF"] = (merged["GAME_DATE"] - merged["EV_LOCAL_DATE"]).abs().dt.days

    # Keep only matches within 1 day
    merged = merged[merged["DATE_DIFF"] <= 1].copy()

    if merged.empty:
        print("All candidate matches were more than 1 day away in date. Nothing to evaluate.")
        return

    # Keep the single best (smallest DATE_DIFF) match per ev_row_id + stat
    merged.sort_values(["ev_row_id", "stat", "DATE_DIFF"], inplace=True)
    merged = merged.drop_duplicates(subset=["ev_row_id", "stat"], keep="first")

    # Drop rows where we still don't have actual stats
    # (GAME_DATE or PTS/REB/AST/FG3M NaN)
    # We'll compute 'actual' below and filter again.
    # --- Compute actual stat for each EV row based on its 'stat' field ---

    def get_actual(row):
        s = row["stat"]
        if s == "PTS":
            return row.get("PTS", np.nan)
        elif s == "REB":
            return row.get("REB", np.nan)
        elif s == "AST":
            return row.get("AST", np.nan)
        elif s == "FG3M":
            return row.get("FG3M", np.nan)
        elif s == "PRA":
            return (
                row.get("PTS", np.nan)
                + row.get("REB", np.nan)
                + row.get("AST", np.nan)
            )
        else:
            return np.nan

    merged["actual"] = merged.apply(get_actual, axis=1)
    merged = merged[merged["actual"].notna()].copy()

    if merged.empty:
        print("No rows had a usable 'actual' stat value after name/date matching.")
        return

    # --- Errors: model_proj comes straight from EV board ---
    merged["error"] = merged["model_proj"] - merged["actual"]
    merged["abs_error"] = merged["error"].abs()

    # --- Print summary by stat ---
    print("\n=== EV Board Accuracy by Stat ===")
    for stat in sorted(merged["stat"].unique()):
        df_s = merged[merged["stat"] == stat]
        if df_s.empty:
            continue
        mae = df_s["abs_error"].mean()
        bias = df_s["error"].mean()
        n = len(df_s)
        print(f"{stat}: n={n}, MAE={mae:.2f}, Bias={bias:+.2f}")

    # --- Team + Position Summary ---
    # We use EV team (from odds) and position from the actuals side if present.
    # Try to find a position column from the actual data:
    pos_col = None
    for cand in ["POSITION", "Pos", "POS", "position"]:
        if cand in merged.columns:
            pos_col = cand
            break

    if pos_col is None:
        merged["POSITION_EVAL"] = "UNKNOWN"
        pos_col = "POSITION_EVAL"

    # We'll use 'team_ev' for grouping to stay consistent with how you bet.
    # 'team_ev' is the team column from the EV board side.
    team_col = "team" if "team" in merged.columns else "TEAM_ev"

    summary_cols = [team_col, pos_col, "stat"]
    summary = (
        merged.groupby(summary_cols, dropna=False)
        .agg(
            n=("error", "size"),
            mae=("abs_error", "mean"),
            bias=("error", "mean"),
        )
        .reset_index()
    )

    # --- Save detailed CSV for inspection ---
    out_csv = DATA_DIR / f"ev_eval_{target_date}.csv"
    merged.to_csv(out_csv, index=False)
    print(f"\nSaved detailed EV evaluation to:\n  {out_csv}")

   # --- Save detailed CSV for inspection ---
    out_csv = DATA_DIR / f"ev_eval_{target_date}.csv"
    merged.to_csv(out_csv, index=False)
    print(f"\nSaved detailed EV evaluation to:\n  {out_csv}")

# --- Save Excel with extra sheets: details + team/position summary ---

# Make sure COMMENCE_EAST is timezone-naive for Excel
    if "COMMENCE_EAST" in merged.columns:
        merged["COMMENCE_EAST"] = merged["COMMENCE_EAST"].dt.tz_localize(None)

    out_xlsx = DATA_DIR / f"ev_eval_{target_date}.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="xlsxwriter") as writer:
    # Keep a cleaner subset of columns in details
        detail_cols = [
            "player", "player_norm",
            "team", "opp",
            "stat", "model_proj", "line",
            "COMMENCE_EAST", "EV_LOCAL_DATE",
            "GAME_DATE",
            "PTS", "REB", "AST", "FG3M",
            "actual", "error", "abs_error",
        ]
        detail_cols = [c for c in detail_cols if c in merged.columns]
        merged[detail_cols].to_excel(writer, sheet_name="details", index=False)
        summary.to_excel(writer, sheet_name="team_pos_summary", index=False)

    print(f"Saved Excel evaluation workbook (with team/position summary) to:\n  {out_xlsx}")


if __name__ == "__main__":
    main()