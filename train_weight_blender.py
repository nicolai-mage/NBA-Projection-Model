from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("data")
PLAYER_FEAT = DATA_DIR / "player_features_all.csv"
MODEL_FILE = DATA_DIR / "player_prop_model_xgb.joblib"
PROFILES_MODEL = DATA_DIR / "player_profiles.joblib"
WEIGHTS_OUT = DATA_DIR / "blend_weights.joblib"


def make_cluster_baseline(df_games, profiles):
    """Compute cluster averages vs opponent."""
    out = {}
    for pid, row in profiles.groupby("PLAYER_ID").first().iterrows():
        opp_dict = {}
        cluster_id = profiles.loc[profiles["PLAYER_ID"] == pid, "CLUSTER"].iloc[0]
        cluster_players = profiles[profiles["CLUSTER"] == cluster_id]["PLAYER_ID"].values

        df_c = df_games[df_games["PLAYER_ID"].isin(cluster_players)]
        averages = {
            opp: df_c[df_c["OPP_TEAM"] == opp][["PTS", "REB", "AST", "FG3M"]].mean()
            for opp in df_c["OPP_TEAM"].unique()
        }
        out[pid] = averages
    return out


def make_similarity_baseline(df_games, profiles, top_k=10):
    """Compute similarity-based means vs opponent."""
    feature_cols = [
        "PTS_PG", "REB_PG", "AST_PG", "FG3_PG", "MIN_PG",
        "PTS_36", "REB_36", "AST_36",
        "AST_per_PTS", "REB_per_PTS", "FG3_per_PTS"
    ]
    X = profiles[feature_cols].to_numpy()
    norms = np.linalg.norm(X, axis=1) + 1e-9

    sim_map = {}
    for idx, row in profiles.iterrows():
        pid = row["PLAYER_ID"]
        v = row[feature_cols].to_numpy()
        v_norm = np.linalg.norm(v) + 1e-9

        sims = (X @ v) / (norms * v_norm)
        sims[idx] = -1

        nn_ids = profiles.iloc[np.argsort(-sims)[:top_k]]["PLAYER_ID"].values
        opp_dict = {}
        for opp in df_games["OPP_TEAM"].unique():
            df_nn = df_games[
                (df_games["PLAYER_ID"].isin(nn_ids)) &
                (df_games["OPP_TEAM"] == opp)
            ]
            opp_dict[opp] = df_nn[["PTS", "REB", "AST", "FG3M"]].mean()
        sim_map[pid] = opp_dict
    return sim_map


def main():
    df = pd.read_csv(PLAYER_FEAT)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    # Load model + profiles
    model_bundle = joblib.load(MODEL_FILE)
    model = model_bundle["model"]
    feature_cols = model_bundle["feature_cols"]

    profiles_bundle = joblib.load(PROFILES_MODEL)
    profiles = profiles_bundle["profiles"]

    print("Computing baselines...")
    cluster_baseline = make_cluster_baseline(df, profiles)
    sim_baseline = make_similarity_baseline(df, profiles)

    # Prepare training set for blender
    rows = []
    for idx, row in df.iterrows():
        pid = row["PLAYER_ID"]
        opp = row["OPP_TEAM"]

        # Model prediction
        xg_pred = model.predict(
            row[feature_cols].to_numpy().reshape(1, -1)
        )[0]

        # cluster baseline
        cbase = cluster_baseline.get(pid, {}).get(opp, None)
        if cbase is None or cbase.isna().any():
            continue

        # similarity baseline
        sbase = sim_baseline.get(pid, {}).get(opp, None)
        if sbase is None or sbase.isna().any():
            continue

        # Actual targets
        target = row[["PTS", "REB", "AST", "FG3M"]].to_numpy()

        rows.append({
            "xg_pts": xg_pred[0],
            "cl_pts": cbase["PTS"],
            "nn_pts": sbase["PTS"],
            "actual_pts": target[0],

            "xg_reb": xg_pred[1],
            "cl_reb": cbase["REB"],
            "nn_reb": sbase["REB"],
            "actual_reb": target[1],

            "xg_ast": xg_pred[2],
            "cl_ast": cbase["AST"],
            "nn_ast": sbase["AST"],
            "actual_ast": target[2],

            "xg_3pm": xg_pred[3],
            "cl_3pm": cbase["FG3M"],
            "nn_3pm": sbase["FG3M"],
            "actual_3pm": target[3],
        })

    df_train = pd.DataFrame(rows)

    weights = {}

    # For each stat, learn optimal blending weights
    for stat in ["pts", "reb", "ast", "3pm"]:
        X = df_train[[f"xg_{stat}", f"cl_{stat}", f"nn_{stat}"]].to_numpy()
        y = df_train[f"actual_{stat}"].to_numpy()

        # Constrained non-negative, sum=1 weights via linear regression + rescaling
        lr = LinearRegression(fit_intercept=False).fit(X, y)
        w = lr.coef_.clip(0)
        w = w / w.sum()

        weights[stat.upper()] = w.tolist()
        print(f"{stat.upper()} weights:", w)

    joblib.dump(weights, WEIGHTS_OUT)
    print("Saved blending weights →", WEIGHTS_OUT)


if __name__ == "__main__":
    main()