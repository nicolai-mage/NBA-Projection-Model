from pathlib import Path
from datetime import datetime
import pandas as pd

from predict_player_props import (
    load_prediction_context,
    load_latest_row_for_player,
    project_player_from_latest,
)
from odds_api import fetch_nba_player_props
from ev_utils import prob_over, prob_under, ev_per_unit

DATA_DIR = Path("data")


def main():
    # 1) Load model + data context once
    ctx = load_prediction_context()

    # ---- Ask user which players are OUT today (league-wide) ----
    print("\nEnter ALL players who are OUT today (any team), comma-separated.")
    print("Example: Ja Morant, Jaren Jackson Jr, Brandon Clarke")
    out_raw = input("Players OUT (blank = none): ").strip()

    if out_raw:
        global_out_names = [s.strip() for s in out_raw.split(",") if s.strip()]
    else:
        global_out_names = []

    print(f"Using {len(global_out_names)} players marked OUT: {global_out_names}\n")

    # 2) Fetch props
    print("Fetching NBA player props from The Odds API...")
    api_rows = fetch_nba_player_props(regions="us", bookmaker_key="fanduel")
    print(f"Fetched {len(api_rows)} player prop rows from API.")

    if not api_rows:
        print("No props returned. This can happen if props aren't posted yet.")
        return

    rows = []

    for r in api_rows:
        player_name = r["player"]
        stat = r["stat"]
        line = r["line"]
        odds_over = r["odds_over"]
        odds_under = r["odds_under"]

        if odds_over is None and odds_under is None:
            continue

        try:
            latest = load_latest_row_for_player(player_name)
        except ValueError:
            print(f"[No data] Skipping player from odds feed: {player_name}")
            continue

        # Use the SAME global list of OUT players for everyone.
        # get_onoff_adjustments() will only apply teammates from the same TEAM.
        out_names = global_out_names

        blended_proj, sigma_map, meta = project_player_from_latest(latest, out_names, ctx)

        if stat not in blended_proj or stat not in sigma_map:
            print(f"[No proj/sigma] Skipping {player_name} {stat}")
            continue

        mean = float(blended_proj[stat])
        sigma = float(sigma_map[stat])

        # Avoid division-by-zero / degenerate sigma
        if sigma <= 0:
            print(f"[Bad sigma] {player_name} {stat} has sigma={sigma}, skipping.")
            continue

        # 4) Probability + EV
        p_over = prob_over(mean, sigma, line)
        p_under = prob_under(mean, sigma, line)

        ev_over = ev_per_unit(p_over, odds_over) if odds_over is not None else None
        ev_under = ev_per_unit(p_under, odds_under) if odds_under is not None else None

        row_out = {
            "game_id": r["game_id"],
            "commence_time": r["commence_time"],
            "home_team": r["home_team"],
            "away_team": r["away_team"],
            "team": meta["TEAM"],
            "opp": meta["OPP_TEAM"],
            "player": player_name,
            "stat": stat,
            "model_proj": mean,
            "line": line,
            "odds_over": odds_over,
            "odds_under": odds_under,
            "p_over": p_over,
            "p_under": p_under,
            "ev_over": ev_over,
            "ev_under": ev_under,
        }

        # ---- Pace-based boosting (uses Vegas total if available) ----
        close_total = latest.get("CLOSE_TOTAL", None)

        if close_total is None or pd.isna(close_total):
            pace_factor = 1.0
        else:
            # Baseline 230: >1 = fast, <1 = slow
            pace_factor = float(close_total) / 230.0

        # Pace-adjusted projection (for info / sorting)
        row_out["pace_factor"] = pace_factor
        row_out["model_proj_pace"] = row_out["model_proj"] * pace_factor

        rows.append(row_out)

    if not rows:
        print("No EV rows generated — likely name mismatches or no usable odds.")
        return

    df = pd.DataFrame(rows)

    # Optional: sort with best Over edges at top
    # If you want best Unders, you can sort by ev_under instead
    if "ev_over" in df.columns:
        df.sort_values("ev_over", ascending=False, inplace=True)

    today_str = datetime.now().strftime("%Y%m%d")
    out_path = DATA_DIR / f"player_ev_board_{today_str}.csv"
    df.to_csv(out_path, index=False)

    print(f"Saved player EV board → {out_path}")
    print("Open this CSV in Excel or Google Sheets and filter/sort by EV / stat / team.")


if __name__ == "__main__":
    main()