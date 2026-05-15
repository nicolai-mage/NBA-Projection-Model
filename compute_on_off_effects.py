from pathlib import Path
import pandas as pd
import numpy as np
import joblib

DATA_DIR = Path("data")
PLAYER_FEAT = DATA_DIR / "player_features_all.csv"
OUT_CSV = DATA_DIR / "on_off_effects.csv"
OUT_JOBLIB = DATA_DIR / "on_off_effects.joblib"

MIN_TARGET_GAMES = 20   # min games for target player
MIN_OFF_GAMES = 5       # min games with teammate OUT to compute effect

STAT_COLS = ["PTS", "REB", "AST", "FG3M", "MIN_float"]


def main():
    print("Loading player game data...")
    df = pd.read_csv(PLAYER_FEAT)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    required = ["TEAM", "PLAYER_ID", "PLAYER_NAME", "OPP_TEAM", "GAME_DATE",
                "PTS", "REB", "AST", "FG3M", "MIN_float"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Required column '{col}' not found in {PLAYER_FEAT}")

    # Build a game key per team/date/opponent
    df["GAME_KEY"] = (
        df["TEAM"].astype(str)
        + "|"
        + df["GAME_DATE"].astype(str)
        + "|"
        + df["OPP_TEAM"].astype(str)
    )

    # Only consider games where player actually played some minutes
    df_played = df[df["MIN_float"].fillna(0) > 0].copy()

    # Unique players per team
    players = df_played[["TEAM", "PLAYER_ID", "PLAYER_NAME"]].drop_duplicates()

    results = []

    print("Computing on/off effects (this may take a few minutes)...")
    teams = players["TEAM"].unique()

    for team in teams:
        team_players = players[players["TEAM"] == team]

        # Precompute game keys per player for this team
        game_keys_by_player = {}
        stats_by_player = {}
        for _, prow in team_players.iterrows():
            pid = prow["PLAYER_ID"]
            df_p = df_played[(df_played["TEAM"] == team) & (df_played["PLAYER_ID"] == pid)].copy()
            if df_p.empty:
                continue

            game_keys_by_player[pid] = set(df_p["GAME_KEY"].unique())
            stats_by_player[pid] = df_p.set_index("GAME_KEY")

        for _, trow in team_players.iterrows():
            target_id = trow["PLAYER_ID"]
            target_name = trow["PLAYER_NAME"]

            if target_id not in game_keys_by_player:
                continue

            target_games = game_keys_by_player[target_id]
            if len(target_games) < MIN_TARGET_GAMES:
                continue  # not enough sample for this player

            df_target_stats = stats_by_player[target_id]

            # iterate teammates on same team (excluding self)
            for _, orow in team_players.iterrows():
                out_id = orow["PLAYER_ID"]
                out_name = orow["PLAYER_NAME"]

                if out_id == target_id:
                    continue

                if out_id not in game_keys_by_player:
                    continue

                teammate_games = game_keys_by_player[out_id]

                games_on = target_games & teammate_games
                games_off = target_games - teammate_games

                if len(games_off) < MIN_OFF_GAMES:
                    continue  # not enough data with teammate out

                # Stats for target when teammate is ON vs OFF
                df_on = df_target_stats.loc[
                    df_target_stats.index.intersection(games_on)
                ]
                df_off = df_target_stats.loc[
                    df_target_stats.index.intersection(games_off)
                ]

                if len(df_on) == 0 or len(df_off) == 0:
                    continue

                on_means = df_on[STAT_COLS].mean()
                off_means = df_off[STAT_COLS].mean()

                deltas = off_means - on_means  # positive = more stats when teammate is OUT

                results.append({
                    "TEAM": team,
                    "PLAYER_ID": target_id,
                    "PLAYER_NAME": target_name,
                    "OUT_PLAYER_ID": out_id,
                    "OUT_PLAYER_NAME": out_name,
                    "N_ON": len(df_on),
                    "N_OFF": len(df_off),
                    "DELTA_PTS": deltas["PTS"],
                    "DELTA_REB": deltas["REB"],
                    "DELTA_AST": deltas["AST"],
                    "DELTA_FG3M": deltas["FG3M"],
                    "DELTA_MIN": deltas["MIN_float"],
                })

    if not results:
        raise RuntimeError("No on/off effects computed. Check MIN_* thresholds or data.")

    onoff_df = pd.DataFrame(results)
    onoff_df.to_csv(OUT_CSV, index=False)
    joblib.dump(onoff_df, OUT_JOBLIB)

    print(f"Saved on/off effects CSV to {OUT_CSV}")
    print(f"Saved on/off effects joblib to {OUT_JOBLIB}")


if __name__ == "__main__":
    main()