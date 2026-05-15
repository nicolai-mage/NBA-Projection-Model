from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data")
PLAYER_RAW = DATA_DIR / "player_gamelogs_all.csv"
TEAM_FEAT = DATA_DIR / "team_features_all.csv"
PLAYER_FEAT = DATA_DIR / "player_features_all.csv"
ODDS_FILE = DATA_DIR / "game_odds.csv"

def parse_minutes(min_str):
    if isinstance(min_str, str) and ":" in min_str:
        m, s = min_str.split(":")
        return int(m) + int(s) / 60
    try:
        return float(min_str)
    except:
        return np.nan

def load_team_features():
    df_t = pd.read_csv(TEAM_FEAT)
    df_t["GAME_DATE"] = pd.to_datetime(df_t["GAME_DATE"])
    return df_t

def build_player_features():
    df = pd.read_csv(PLAYER_RAW)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    # 🔹 Drop any rows where MATCHUP is missing (same issue as before)
    df = df.dropna(subset=["MATCHUP"]).copy()

    # Treat MATCHUP as string safely
    df["MATCHUP"] = df["MATCHUP"].astype(str)

    # Basic context: home vs away, minutes
    df["HOME"] = df["MATCHUP"].apply(lambda x: 0 if "@" in x else 1)
    df["MIN_float"] = df["MIN"].apply(parse_minutes)

    # Team & opponent abbreviations
    df["TEAM"] = df["TEAM_ABBREVIATION"]
    df["OPP_TEAM"] = df["MATCHUP"].str.split().str[-1]

    df_team = load_team_features()

    # --- Merge TEAM features ---
    team_cols = ["TEAM_ABBREVIATION", "GAME_DATE"] + \
                [c for c in df_team.columns if "TEAM_PTS" in c]

    team_for = df_team[team_cols].rename(columns={
        "TEAM_ABBREVIATION": "TEAM"
    })

    df = df.merge(
        team_for,
        on=["TEAM", "GAME_DATE"],
        how="left"
    )

    # --- Merge OPPONENT features ---
    opp_for = df_team[team_cols].rename(columns={
        "TEAM_ABBREVIATION": "OPP_TEAM",
        "TEAM_PTS_FOR_avg_last5": "OPP_PTS_FOR_avg_last5",
        "TEAM_PTS_AGAINST_avg_last5": "OPP_PTS_AGAINST_avg_last5",
        "TEAM_PTS_FOR_avg_last10": "OPP_PTS_FOR_avg_last10",
        "TEAM_PTS_AGAINST_avg_last10": "OPP_PTS_AGAINST_avg_last10",
    })

    df = df.merge(
        opp_for,
        on=["OPP_TEAM", "GAME_DATE"],
        how="left"
    )

    # --- Rolling player-specific stats & rest days ---
    out = []
    for pid, grp in df.groupby("PLAYER_ID"):
        grp = grp.sort_values("GAME_DATE").copy()

        grp["REST_DAYS"] = grp["GAME_DATE"].diff().dt.days
        grp["REST_DAYS"] = grp["REST_DAYS"].fillna(grp["REST_DAYS"].median())

        for window in [3, 5, 10]:
            for col in ["PTS", "REB", "AST", "FG3M", "MIN_float"]:
                grp[f"{col}_avg_last{window}"] = (
                    grp[col].shift(1).rolling(window).mean()
                )

        out.append(grp)

    df_feat = pd.concat(out, ignore_index=True)

    if ODDS_FILE.exists():
        print("Merging Vegas totals/spreads into player dataset...")

        odds = pd.read_csv(ODDS_FILE)
        odds["GAME_DATE"] = pd.to_datetime(odds["GAME_DATE"]).dt.date

        # Build implied scores for home/away
        odds["HOME_IMPLIED"] = odds["CLOSE_TOTAL"] / 2 - odds["CLOSE_SPREAD_HOME"] / 2
        odds["AWAY_IMPLIED"] = odds["CLOSE_TOTAL"] / 2 + odds["CLOSE_SPREAD_HOME"] / 2

        # Home perspective
        home_rows = odds.rename(columns={
            "HOME_TEAM": "TEAM",
            "AWAY_TEAM": "OPP_TEAM",
            "HOME_IMPLIED": "TEAM_IMPLIED",
            "AWAY_IMPLIED": "OPP_IMPLIED",
        })[["GAME_DATE", "TEAM", "OPP_TEAM",
            "CLOSE_TOTAL", "CLOSE_SPREAD_HOME",
            "TEAM_IMPLIED", "OPP_IMPLIED"]]

        # Away perspective (invert spread)
        away_rows = odds.rename(columns={
            "AWAY_TEAM": "TEAM",
            "HOME_TEAM": "OPP_TEAM",
            "AWAY_IMPLIED": "TEAM_IMPLIED",
            "HOME_IMPLIED": "OPP_IMPLIED",
        }).copy()
        away_rows["CLOSE_SPREAD_HOME"] = -away_rows["CLOSE_SPREAD_HOME"]
        away_rows = away_rows[["GAME_DATE", "TEAM", "OPP_TEAM",
                               "CLOSE_TOTAL", "CLOSE_SPREAD_HOME",
                               "TEAM_IMPLIED", "OPP_IMPLIED"]]

        vegas_team = pd.concat([home_rows, away_rows], ignore_index=True)

        # Merge into df_feat
        df_feat["GAME_DATE_ONLY"] = df_feat["GAME_DATE"].dt.date

        df_feat = df_feat.merge(
            vegas_team,
            left_on=["GAME_DATE_ONLY", "TEAM", "OPP_TEAM"],
            right_on=["GAME_DATE", "TEAM", "OPP_TEAM"],
            how="left",
        )

        df_feat.drop(columns=["GAME_DATE_ONLY", "GAME_DATE_y"], inplace=True, errors="ignore")
        df_feat.rename(columns={"GAME_DATE_x": "GAME_DATE"}, inplace=True)

        # === PaceRating derived from Vegas total ===
        df_feat["PACE_VEGAS"] = df_feat["CLOSE_TOTAL"] / 230.0

    else:
        print("No game_odds.csv found – Vegas context skipped.")
    # Drop rows missing any of the key rolling/team/opponent features
    cols_to_check = [c for c in df_feat.columns if "avg_last" in c] + [
        "TEAM_PTS_FOR_avg_last5",
        "TEAM_PTS_AGAINST_avg_last5",
        "OPP_PTS_FOR_avg_last5",
        "OPP_PTS_AGAINST_avg_last5",
    ]
    cols_to_check = [c for c in cols_to_check if c in df_feat.columns]

    df_feat = df_feat.dropna(subset=cols_to_check)

    df_feat.to_csv(PLAYER_FEAT, index=False)
    print("Saved player feature dataset with opponent context to", PLAYER_FEAT)

if __name__ == "__main__":
    build_player_features()