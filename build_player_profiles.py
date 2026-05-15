from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import joblib

DATA_DIR = Path("data")
PLAYER_FEAT = DATA_DIR / "player_features_all.csv"
PROFILES_CSV = DATA_DIR / "player_profiles.csv"
PROFILES_MODEL = DATA_DIR / "player_profiles.joblib"

MIN_GAMES = 15  # minimum games to keep a player profile
N_CLUSTERS = 8  # number of archetype clusters


def main():
    df = pd.read_csv(PLAYER_FEAT)

    # Make sure basic columns exist
    needed = ["PLAYER_ID", "PLAYER_NAME", "PTS", "REB", "AST", "FG3M", "MIN_float"]
    for col in needed:
        if col not in df.columns:
            raise ValueError(f"Column {col} not found in {PLAYER_FEAT}")

    # Group by player and build per-player profile features
    profiles = []
    for pid, grp in df.groupby("PLAYER_ID"):
        name = grp["PLAYER_NAME"].iloc[0]
        n_games = len(grp)

        if n_games < MIN_GAMES:
            continue  # skip small samples

        pts_pg = grp["PTS"].mean()
        reb_pg = grp["REB"].mean()
        ast_pg = grp["AST"].mean()
        fg3_pg = grp["FG3M"].mean()
        min_pg = grp["MIN_float"].mean()

        # Avoid division by zero
        min_pg_safe = max(min_pg, 1e-3)
        pts_per36 = pts_pg * 36.0 / min_pg_safe
        reb_per36 = reb_pg * 36.0 / min_pg_safe
        ast_per36 = ast_pg * 36.0 / min_pg_safe

        # Simple style ratios
        scoring_share_ast = ast_pg / max(pts_pg, 1e-3)
        scoring_share_reb = reb_pg / max(pts_pg, 1e-3)
        threes_per_pts = fg3_pg / max(pts_pg, 1e-3)

        profiles.append({
            "PLAYER_ID": pid,
            "PLAYER_NAME": name,
            "N_GAMES": n_games,
            "PTS_PG": pts_pg,
            "REB_PG": reb_pg,
            "AST_PG": ast_pg,
            "FG3_PG": fg3_pg,
            "MIN_PG": min_pg,
            "PTS_36": pts_per36,
            "REB_36": reb_per36,
            "AST_36": ast_per36,
            "AST_per_PTS": scoring_share_ast,
            "REB_per_PTS": scoring_share_reb,
            "FG3_per_PTS": threes_per_pts,
        })

    if not profiles:
        raise RuntimeError("No player profiles created. Check MIN_GAMES or input data.")

    df_prof = pd.DataFrame(profiles)

    feature_cols = [
        "PTS_PG", "REB_PG", "AST_PG", "FG3_PG", "MIN_PG",
        "PTS_36", "REB_36", "AST_36",
        "AST_per_PTS", "REB_per_PTS", "FG3_per_PTS",
    ]

    # Fill any NaNs with 0 for clustering
    df_prof[feature_cols] = df_prof[feature_cols].fillna(0.0)

    # Scale and cluster
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_prof[feature_cols])

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    df_prof["CLUSTER"] = clusters

    # Save profiles CSV (for debugging / inspection)
    df_prof.to_csv(PROFILES_CSV, index=False)
    print("Saved player profiles to", PROFILES_CSV)

    # Save bundle for calculator use
    bundle = {
        "feature_cols": feature_cols,
        "scaler": scaler,
        "kmeans": kmeans,
        "profiles": df_prof,
    }
    joblib.dump(bundle, PROFILES_MODEL)
    print("Saved player profile model to", PROFILES_MODEL)


if __name__ == "__main__":
    main()