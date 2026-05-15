# build_game_odds_csv.py

import pandas as pd
from pathlib import Path
from odds_api import fetch_nba_game_lines

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
ODDS_FILE = DATA_DIR / "game_odds.csv"

def main():
    print("Fetching NBA game spreads + totals from Odds API...")
    rows = fetch_nba_game_lines()

    if not rows:
        print("No game lines returned from API.")
        return

    df = pd.DataFrame(rows)
    df["GAME_DATE"] = pd.to_datetime(df["commence_time"]).dt.date

    df = df[[
        "GAME_DATE",
        "HOME_TEAM",
        "AWAY_TEAM",
        "CLOSE_TOTAL",
        "CLOSE_SPREAD_HOME",
    ]]

    df.to_csv(ODDS_FILE, index=False)
    print("Saved:", ODDS_FILE)

if __name__ == "__main__":
    main()