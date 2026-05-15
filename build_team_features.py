from pathlib import Path
import pandas as pd
import numpy as np

DATA_DIR = Path("data")
TEAM_RAW = DATA_DIR / "team_gamelogs_all.csv"
TEAM_FEAT = DATA_DIR / "team_features_all.csv"

def build_team_features():
    df = pd.read_csv(TEAM_RAW)

    # Ensure GAME_DATE is datetime
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    # 🔹 Drop any rows where MATCHUP is missing (these break the logic)
    df = df.dropna(subset=["MATCHUP"]).copy()

    # Now MATCHUP is safe to treat as string
    df["MATCHUP"] = df["MATCHUP"].astype(str)

    # Identify home (vs.) / away (@)
    df["IS_HOME"] = df["MATCHUP"].apply(lambda s: 0 if "@" in s else 1)
    df["OPP_TEAM"] = df["MATCHUP"].str.split().str[-1]

    # Game key: date + sorted team abbreviations
    df["GAME_KEY"] = df.apply(
        lambda r: f"{r['GAME_DATE'].date()}_" +
                  "_".join(sorted([r["TEAM_ABBREVIATION"], r["OPP_TEAM"]])),
        axis=1
    )

    # Split into home / away to get points for each side
    home_df = df[df["IS_HOME"] == 1].copy()
    away_df = df[df["IS_HOME"] == 0].copy()

    home_pts = home_df[["GAME_KEY", "PTS"]].rename(columns={"PTS": "PTS_HOME"})
    away_pts = away_df[["GAME_KEY", "PTS"]].rename(columns={"PTS": "PTS_AWAY"})

    pts_merged = home_pts.merge(away_pts, on="GAME_KEY")

    # Join back to team logs
    df = df.merge(pts_merged, on="GAME_KEY", how="left")

    # For each row, compute points for/against from that team's perspective
    def pts_for_against(row):
        if row["IS_HOME"] == 1:
            return pd.Series({"PTS_FOR": row["PTS_HOME"], "PTS_AGAINST": row["PTS_AWAY"]})
        else:
            return pd.Series({"PTS_FOR": row["PTS_AWAY"], "PTS_AGAINST": row["PTS_HOME"]})

    df[["PTS_FOR", "PTS_AGAINST"]] = df.apply(pts_for_against, axis=1)

    # Sort by team & date
    df.sort_values(["TEAM_ABBREVIATION", "GAME_DATE"], inplace=True)

    out = []
    for team, grp in df.groupby("TEAM_ABBREVIATION"):
        grp = grp.sort_values("GAME_DATE").copy()

        # Rolling offense & defense
        for window in [5, 10]:
            grp[f"TEAM_PTS_FOR_avg_last{window}"] = (
                grp["PTS_FOR"].shift(1).rolling(window).mean()
            )
            grp[f"TEAM_PTS_AGAINST_avg_last{window}"] = (
                grp["PTS_AGAINST"].shift(1).rolling(window).mean()
            )

        out.append(grp)

    df_feat = pd.concat(out, ignore_index=True)

    # Keep only rows where rolling team stats exist
    cols_needed = [c for c in df_feat.columns if "TEAM_PTS" in c]
    df_feat = df_feat.dropna(subset=cols_needed)

    df_feat.to_csv(TEAM_FEAT, index=False)
    print("Saved team feature dataset to", TEAM_FEAT)

if __name__ == "__main__":
    build_team_features()