from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from math import erf, sqrt

def load_prediction_context():
    """
    Load all the heavy stuff once: model, profiles, games, players, blend weights, on/off.
    Returns a dict you can pass around.
    """
    model_bundle = joblib.load(MODEL_FILE)
    profiles_bundle = joblib.load(PROFILES_MODEL)
    blend_weights = joblib.load(BLEND_WEIGHTS_FILE)
    onoff_df = joblib.load(ONOFF_FILE)

    df_games = pd.read_csv(PLAYER_FEAT)
    df_games["GAME_DATE"] = pd.to_datetime(df_games["GAME_DATE"])

    df_players = df_games[["TEAM", "PLAYER_ID", "PLAYER_NAME"]].drop_duplicates()

    ctx = {
        "model_bundle": model_bundle,
        "profiles_bundle": profiles_bundle,
        "blend_weights": blend_weights,
        "onoff_df": onoff_df,
        "df_games": df_games,
        "df_players": df_players,
    }
    return ctx
    
DATA_DIR = Path("data")
PLAYER_FEAT = DATA_DIR / "player_features_all.csv"
MODEL_FILE = DATA_DIR / "player_prop_model_xgb.joblib"
PROFILES_MODEL = DATA_DIR / "player_profiles.joblib"
BLEND_WEIGHTS_FILE = DATA_DIR / "blend_weights.joblib"
ONOFF_FILE = DATA_DIR / "on_off_effects.joblib"

STAT_COLS = ["PTS", "REB", "AST", "FG3M"]

    
def load_latest_row_for_player(player_name: str):
    import unicodedata
    import re

    def normalize(n):
        n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode()
        n = n.replace(".", "")
        n = re.sub(r"\s+", " ", n).strip()
        return n.lower()

    df = pd.read_csv(PLAYER_FEAT)
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    df["NAME_CLEAN"] = df["PLAYER_NAME"].apply(normalize)
    name_clean = normalize(player_name)

    # Exact clean match
    df_player = df[df["NAME_CLEAN"] == name_clean].copy()
    if df_player.empty:
        # Partial contains
        df_player = df[df["NAME_CLEAN"].str.contains(name_clean)].copy()
    if df_player.empty:
        raise ValueError(f"No data found for player '{player_name}'.")

    df_player.sort_values("GAME_DATE", inplace=True)
    return df_player.iloc[-1]


def normal_cdf(x, mean, sigma):
    z = (x - mean) / (sigma + 1e-9)
    return 0.5 * (1 + erf(z / sqrt(2)))


def american_odds_to_profit_per_unit(odds: float) -> float:
    """American odds → profit per 1 unit staked."""
    if odds > 0:
        return odds / 100.0
    else:
        return 100.0 / abs(odds)


def build_lines_interactively():
    """
    Ask the user which lines and OVER/UNDER odds they want to enter.
    Returns dict: stat -> {"line": float, "odds_over": float|None, "odds_under": float|None}
    """
    print("\nEnter your prop lines (press Enter to skip a stat).")
    print("You can optionally enter American odds for the OVER and UNDER (e.g. -110, +105).")

    lines = {}
    for stat in ["PTS", "REB", "AST", "FG3M", "PRA"]:
        raw_line = input(f"  {stat} line: ").strip()
        if raw_line == "":
            continue

        try:
            line_val = float(raw_line)
        except ValueError:
            print(f"    Couldn't parse '{raw_line}' as a number, skipping {stat}.")
            continue

        raw_odds_over = input(f"    OVER odds for {stat} (e.g. -110, +105) [optional]: ").strip()
        odds_over = None
        if raw_odds_over != "":
            try:
                odds_over = float(raw_odds_over)
            except ValueError:
                print(f"    Couldn't parse '{raw_odds_over}' as odds. Over EV will be skipped for {stat}.")
                odds_over = None

        raw_odds_under = input(f"    UNDER odds for {stat} (e.g. -110, +105) [optional]: ").strip()
        odds_under = None
        if raw_odds_under != "":
            try:
                odds_under = float(raw_odds_under)
            except ValueError:
                print(f"    Couldn't parse '{raw_odds_under}' as odds. Under EV will be skipped for {stat}.")
                odds_under = None

        lines[stat] = {
            "line": line_val,
            "odds_over": odds_over,
            "odds_under": odds_under,
        }

    return lines


def compute_cluster_and_similarity_baselines(latest, df_games, profiles_bundle, top_k=10):
    """
    Archetype + similarity baselines for this player & opponent.
    Returns:
      cluster_means (dict or None),
      nn_means (dict or None)
    """
    df_prof = profiles_bundle["profiles"]
    feature_cols = profiles_bundle["feature_cols"]

    opp_team = latest.get("OPP_TEAM", None)
    player_id = latest.get("PLAYER_ID", None)

    if opp_team is None or player_id is None:
        return None, None

    if player_id not in df_prof["PLAYER_ID"].values:
        return None, None

    # ---- locate player profile row ----
    prof_idx = df_prof.index[df_prof["PLAYER_ID"] == player_id][0]
    row_prof = df_prof.loc[prof_idx]
    cluster_id = row_prof["CLUSTER"]

    # ======================
    # 1) Cluster baseline
    # ======================
    cluster_ids = df_prof[df_prof["CLUSTER"] == cluster_id]["PLAYER_ID"].unique()
    df_cluster_opp = df_games[
        (df_games["PLAYER_ID"].isin(cluster_ids)) &
        (df_games["OPP_TEAM"] == opp_team)
    ]

    if len(df_cluster_opp) >= 30:
        base_cluster_df = df_cluster_opp
    else:
        base_cluster_df = df_games[df_games["PLAYER_ID"].isin(cluster_ids)]

    if len(base_cluster_df) > 0:
        cluster_means = base_cluster_df[STAT_COLS].mean().to_dict()
    else:
        cluster_means = None

    # ======================
    # 2) Similar-player baseline
    # ======================
    X = df_prof[feature_cols].to_numpy()
    v = row_prof[feature_cols].to_numpy()
    norms = np.linalg.norm(X, axis=1) + 1e-9
    v_norm = np.linalg.norm(v) + 1e-9

    sims = (X @ v) / (norms * v_norm)
    sims[prof_idx] = -1.0  # exclude self
    top_idx = np.argsort(-sims)[:top_k]
    nn_ids = df_prof.iloc[top_idx]["PLAYER_ID"].values

    df_nn_opp = df_games[
        (df_games["PLAYER_ID"].isin(nn_ids)) &
        (df_games["OPP_TEAM"] == opp_team)
    ]

    if len(df_nn_opp) >= 20:
        base_nn_df = df_nn_opp
    else:
        base_nn_df = df_games[df_games["PLAYER_ID"].isin(nn_ids)]

    if len(base_nn_df) > 0:
        nn_means = base_nn_df[STAT_COLS].mean().to_dict()
    else:
        nn_means = None

    return cluster_means, nn_means


def get_onoff_adjustments(team, player_id, out_names, df_players, onoff_df):
    """
    Given:
      - team (string)
      - player_id (int)  → target player
      - out_names: list of teammate name fragments (strings, case-insensitive)
    Returns a dict with additive adjustments for:
      PTS, REB, AST, FG3M, MIN_float
    """
    if not out_names:
        return {k: 0.0 for k in ["PTS", "REB", "AST", "FG3M", "MIN_float"]}

    adj = {k: 0.0 for k in ["PTS", "REB", "AST", "FG3M", "MIN_float"]}

    team_players = df_players[df_players["TEAM"] == team].copy()
    team_players["NAME_LOWER"] = team_players["PLAYER_NAME"].str.lower()

    for name in out_names:
        nlower = name.strip().lower()
        if not nlower:
            continue

        cand = team_players[team_players["NAME_LOWER"].str.contains(nlower)]
        if cand.empty:
            print(f"    [On/Off] No teammate match found for '{name}' on team {team}. Skipping.")
            continue

        row_t = cand.iloc[0]
        out_id = row_t["PLAYER_ID"]
        out_name_full = row_t["PLAYER_NAME"]

        rows = onoff_df[
            (onoff_df["TEAM"] == team)
            & (onoff_df["PLAYER_ID"] == player_id)
            & (onoff_df["OUT_PLAYER_ID"] == out_id)
        ]

        if rows.empty:
            print(f"    [On/Off] No on/off data for {out_name_full} affecting this player. Skipping.")
            continue

        r = rows.iloc[0]
        n_on = float(r["N_ON"])
        n_off = float(r["N_OFF"])

        # Require at least a bit of balance: both with and without this teammate
        if n_on < 5 or n_off < 5:
            print(
                f"    [On/Off] Not enough balanced sample for {out_name_full} "
                f"(N_on={n_on:.0f}, N_off={n_off:.0f}) → skipping this teammate."
            )
            continue

        # Shrink effect if sample sizes are small-ish
        # The more games we have with and without, the closer weight → 1
        weight = min(1.0, n_on / 20.0, n_off / 20.0)

        print(
            f"    [On/Off] Applying effect for teammate OUT: {out_name_full} "
            f"(N_on={n_on:.0f}, N_off={n_off:.0f}, weight={weight:.2f})"
        )

        adj["PTS"]      += float(r["DELTA_PTS"])   * weight
        adj["REB"]      += float(r["DELTA_REB"])   * weight
        adj["AST"]      += float(r["DELTA_AST"])   * weight
        adj["FG3M"]     += float(r["DELTA_FG3M"])  * weight
        adj["MIN_float"]+= float(r["DELTA_MIN"])   * weight

    return adj
    
def get_historical_combo_effects(team, player_id, out_names, df_games, df_players, min_games=5):
    """
    Real-game historical combo splits:
      - Find games where target player played for TEAM
      - And all listed teammates (out_names) did NOT play
    Returns:
      (delta_dict, n_off_games) or (None, 0)
    Where delta_dict has keys: PTS, REB, AST, FG3M, MIN_float
    """
    if player_id is None or not out_names:
        return None, 0

    # Map out_names -> PLAYER_IDs on this team
    team_players = df_players[df_players["TEAM"] == team].copy()
    team_players["NAME_LOWER"] = team_players["PLAYER_NAME"].str.lower()

    out_ids = []
    for name in out_names:
        nlower = name.strip().lower()
        if not nlower:
            continue
        cand = team_players[team_players["NAME_LOWER"].str.contains(nlower)]
        if cand.empty:
            # no match found
            continue
        out_ids.append(cand.iloc[0]["PLAYER_ID"])

    if not out_ids:
        return None, 0

    # Ensure GAME_KEY exists
    if "GAME_KEY" not in df_games.columns:
        df_games["GAME_KEY"] = (
            df_games["TEAM"].astype(str)
            + "|"
            + df_games["GAME_DATE"].astype(str)
            + "|"
            + df_games["OPP_TEAM"].astype(str)
        )

    # All games where target played for this team
    df_target = df_games[
        (df_games["TEAM"] == team)
        & (df_games["PLAYER_ID"] == player_id)
        & (df_games["MIN_float"].fillna(0) > 0)
    ].copy()
    if df_target.empty:
        return None, 0

    # Base season averages for target
    base_means = df_target[["PTS", "REB", "AST", "FG3M", "MIN_float"]].mean()

    # Games where any out teammate played
    df_out = df_games[
        (df_games["TEAM"] == team)
        & (df_games["PLAYER_ID"].isin(out_ids))
        & (df_games["MIN_float"].fillna(0) > 0)
    ]
    games_with_out_present = set(df_out["GAME_KEY"].unique())

    # Filter target games where none of the out_ids played
    df_target_off = df_target[~df_target["GAME_KEY"].isin(games_with_out_present)]
    n_off = len(df_target_off)
    if n_off < min_games:
        return None, n_off  # not enough sample

    off_means = df_target_off[["PTS", "REB", "AST", "FG3M", "MIN_float"]].mean()

    deltas = off_means - base_means  # positive = better when these guys are OUT
    delta_dict = {
        "PTS": float(deltas["PTS"]),
        "REB": float(deltas["REB"]),
        "AST": float(deltas["AST"]),
        "FG3M": float(deltas["FG3M"]),
        "MIN_float": float(deltas["MIN_float"]),
    }
    return delta_dict, n_off
    
def project_player_from_latest(latest_row, out_names, ctx):
    """
    Core projection logic for one player.
    No prints, no input() – just math.
    Returns:
      blended_proj: dict with PTS, REB, AST, FG3M, PRA, PR, PA, RA
      sigma_map: dict with sigma for each stat
      metadata: dict with TEAM, OPP_TEAM, PLAYER_ID, predicted_min
    """
    from math import sqrt

    model_bundle   = ctx["model_bundle"]
    profiles_bundle = ctx["profiles_bundle"]
    blend_weights  = ctx["blend_weights"]
    onoff_df       = ctx["onoff_df"]
    df_games       = ctx["df_games"]
    df_players     = ctx["df_players"]

    model           = model_bundle["model"]
    feature_cols    = model_bundle["feature_cols"]
    target_cols     = model_bundle["target_cols"]
    sigma_arr       = model_bundle["sigma"]

    sigma_map = dict(zip(target_cols, sigma_arr))
    sigma_map["PRA"] = sqrt(sigma_map["PTS"]**2 + sigma_map["REB"]**2 + sigma_map["AST"]**2)
    sigma_map["PR"]  = sqrt(sigma_map["PTS"]**2 + sigma_map["REB"]**2)
    sigma_map["PA"]  = sqrt(sigma_map["PTS"]**2 + sigma_map["AST"]**2)
    sigma_map["RA"]  = sqrt(sigma_map["REB"]**2 + sigma_map["AST"]**2)

    team      = latest_row.get("TEAM", latest_row.get("TEAM_ABBREVIATION", "UNK"))
    opp_team  = latest_row.get("OPP_TEAM", "UNK")
    player_id = latest_row.get("PLAYER_ID", None)

    # ---------- On/off + combo adjustments ----------
    if player_id is not None and out_names:
        onoff_adj = get_onoff_adjustments(team, player_id, out_names, df_players, onoff_df)
        combo_delta, n_off_combo = get_historical_combo_effects(
            team, player_id, out_names, df_games, df_players, min_games=5
        )
        if combo_delta is not None:
            alpha = 0.5
            for key in ["PTS", "REB", "AST", "FG3M", "MIN_float"]:
                onoff_val = onoff_adj.get(key, 0.0)
                combo_val = combo_delta.get(key, 0.0)
                onoff_adj[key] = (1 - alpha) * onoff_val + alpha * combo_val
    else:
        onoff_adj = {k: 0.0 for k in ["PTS", "REB", "AST", "FG3M", "MIN_float"]}

    # ---------- Base model ----------
    x = latest_row[feature_cols].copy()
    x = pd.to_numeric(x, errors="coerce")
    X_input = x.to_frame().T.to_numpy(dtype=float)

    y_pred = model.predict(X_input)[0]
    proj_model = dict(zip(target_cols, y_pred))

    # apply on/off deltas
    for stat in ["PTS", "REB", "AST", "FG3M"]:
        proj_model[stat] += onoff_adj.get(stat, 0.0)

    # ---------- Archetype + similar-player baselines ----------
    cluster_means, nn_means = compute_cluster_and_similarity_baselines(
        latest_row, df_games, profiles_bundle, top_k=10
    )

    blended_proj = {}
    for stat in ["PTS", "REB", "AST", "FG3M"]:
        base_w = blend_weights.get(stat, [1.0, 0.0, 0.0])  # [model, cluster, nn]
        w_model, w_cluster, w_nn = base_w

        components = [(proj_model[stat], w_model)]
        if cluster_means is not None and stat in cluster_means and not pd.isna(cluster_means[stat]):
            components.append((cluster_means[stat], w_cluster))
        if nn_means is not None and stat in nn_means and not pd.isna(nn_means[stat]):
            components.append((nn_means[stat], w_nn))

        w_sum = sum(w for _, w in components)
        if w_sum == 0:
            blended = proj_model[stat]
        else:
            blended = sum(v * w for v, w in components) / w_sum

        blended_proj[stat] = blended

    # derived combos
    blended_proj["PRA"] = blended_proj["PTS"] + blended_proj["REB"] + blended_proj["AST"]
    blended_proj["PR"]  = blended_proj["PTS"] + blended_proj["REB"]
    blended_proj["PA"]  = blended_proj["PTS"] + blended_proj["AST"]
    blended_proj["RA"]  = blended_proj["REB"] + blended_proj["AST"]

    # minutes context (optional)
    if player_id is not None:
        df_player_hist = df_games[
            (df_games["TEAM"] == team)
            & (df_games["PLAYER_ID"] == player_id)
            & (df_games["MIN_float"].notna())
        ].sort_values("GAME_DATE")
        recent = df_player_hist.tail(10)
        if not recent.empty:
            recent_min = recent["MIN_float"].mean()
        else:
            recent_min = latest_row.get("MIN_float", np.nan)
    else:
        recent_min = latest_row.get("MIN_float", np.nan)

    if not pd.isna(recent_min):
        base_min = recent_min + onoff_adj.get("MIN_float", 0.0)
        predicted_min = max(10.0, min(44.0, base_min))
    else:
        predicted_min = np.nan

    meta = {
        "TEAM": team,
        "OPP_TEAM": opp_team,
        "PLAYER_ID": player_id,
        "predicted_min": predicted_min,
    }
    return blended_proj, sigma_map, meta 
def project_player_from_latest(latest_row, out_names, ctx):
    """
    Core projection logic for one player.
    No prints, no input() – just math.
    Returns:
      blended_proj: dict with PTS, REB, AST, FG3M, PRA, PR, PA, RA
      sigma_map: dict with sigma for each stat
      metadata: dict with TEAM, OPP_TEAM, PLAYER_ID, predicted_min
    """
    from math import sqrt

    model_bundle    = ctx["model_bundle"]
    profiles_bundle = ctx["profiles_bundle"]
    blend_weights   = ctx["blend_weights"]
    onoff_df        = ctx["onoff_df"]
    df_games        = ctx["df_games"]
    df_players      = ctx["df_players"]

    model        = model_bundle["model"]
    feature_cols = model_bundle["feature_cols"]
    target_cols  = model_bundle["target_cols"]
    sigma_arr    = model_bundle["sigma"]

    # Build sigma map (includes combos)
    sigma_map = dict(zip(target_cols, sigma_arr))
    sigma_map["PRA"] = sqrt(sigma_map["PTS"]**2 + sigma_map["REB"]**2 + sigma_map["AST"]**2)
    sigma_map["PR"]  = sqrt(sigma_map["PTS"]**2 + sigma_map["REB"]**2)
    sigma_map["PA"]  = sqrt(sigma_map["PTS"]**2 + sigma_map["AST"]**2)
    sigma_map["RA"]  = sqrt(sigma_map["REB"]**2 + sigma_map["AST"]**2)

    team      = latest_row.get("TEAM", latest_row.get("TEAM_ABBREVIATION", "UNK"))
    opp_team  = latest_row.get("OPP_TEAM", "UNK")
    player_id = latest_row.get("PLAYER_ID", None)

    # ---------- On/off + combo adjustments ----------
    if player_id is not None and out_names:
        onoff_adj = get_onoff_adjustments(team, player_id, out_names, df_players, onoff_df)
        combo_delta, n_off_combo = get_historical_combo_effects(
            team, player_id, out_names, df_games, df_players, min_games=5
        )
        if combo_delta is not None:
            alpha = 0.5
            for key in ["PTS", "REB", "AST", "FG3M", "MIN_float"]:
                onoff_val = onoff_adj.get(key, 0.0)
                combo_val = combo_delta.get(key, 0.0)
                onoff_adj[key] = (1 - alpha) * onoff_val + alpha * combo_val
    else:
        onoff_adj = {k: 0.0 for k in ["PTS", "REB", "AST", "FG3M", "MIN_float"]}

    # ---------- Base model prediction ----------
    x = latest_row[feature_cols].copy()
    x = pd.to_numeric(x, errors="coerce")
    X_input = x.to_frame().T.to_numpy(dtype=float)

    y_pred = model.predict(X_input)[0]
    proj_model = dict(zip(target_cols, y_pred))

    # apply on/off deltas
    for stat in ["PTS", "REB", "AST", "FG3M"]:
        proj_model[stat] += onoff_adj.get(stat, 0.0)

    # ---------- Archetype + similar-player baselines ----------
    cluster_means, nn_means = compute_cluster_and_similarity_baselines(
        latest_row, df_games, profiles_bundle, top_k=10
    )

    blended_proj = {}
    for stat in ["PTS", "REB", "AST", "FG3M"]:
        base_w = blend_weights.get(stat, [1.0, 0.0, 0.0])  # [model, cluster, nn]
        w_model, w_cluster, w_nn = base_w

        components = [(proj_model[stat], w_model)]
        if cluster_means is not None and stat in cluster_means and not pd.isna(cluster_means[stat]):
            components.append((cluster_means[stat], w_cluster))
        if nn_means is not None and stat in nn_means and not pd.isna(nn_means[stat]):
            components.append((nn_means[stat], w_nn))

        w_sum = sum(w for _, w in components)
        if w_sum == 0:
            blended = proj_model[stat]
        else:
            blended = sum(v * w for v, w in components) / w_sum

        blended_proj[stat] = blended

    # derived combos
    blended_proj["PRA"] = blended_proj["PTS"] + blended_proj["REB"] + blended_proj["AST"]
    blended_proj["PR"]  = blended_proj["PTS"] + blended_proj["REB"]
    blended_proj["PA"]  = blended_proj["PTS"] + blended_proj["AST"]
    blended_proj["RA"]  = blended_proj["REB"] + blended_proj["AST"]

    # minutes context (optional)
    if player_id is not None:
        df_player_hist = df_games[
            (df_games["TEAM"] == team)
            & (df_games["PLAYER_ID"] == player_id)
            & (df_games["MIN_float"].notna())
        ].sort_values("GAME_DATE")
        recent = df_player_hist.tail(10)
        if not recent.empty:
            recent_min = recent["MIN_float"].mean()
        else:
            recent_min = latest_row.get("MIN_float", np.nan)
    else:
        recent_min = latest_row.get("MIN_float", np.nan)

    if not pd.isna(recent_min):
        base_min = recent_min + onoff_adj.get("MIN_float", 0.0)
        predicted_min = max(10.0, min(44.0, base_min))
    else:
        predicted_min = np.nan

    meta = {
        "TEAM": team,
        "OPP_TEAM": opp_team,
        "PLAYER_ID": player_id,
        "predicted_min": predicted_min,
    }
    return blended_proj, sigma_map, meta
    
def main():
    # Load base model + metadata
    model_bundle = joblib.load(MODEL_FILE)
    model = model_bundle["model"]
    feature_cols_model = model_bundle["feature_cols"]
    target_cols = model_bundle["target_cols"]   # ["PTS","REB","AST","FG3M"]
    sigma = model_bundle["sigma"]

    # Load profiles + full game logs
    profiles_bundle = joblib.load(PROFILES_MODEL)
    df_games = pd.read_csv(PLAYER_FEAT)
    df_games["GAME_DATE"] = pd.to_datetime(df_games["GAME_DATE"])

    # Players for name → ID mapping (per team)
    df_players = df_games[["TEAM", "PLAYER_ID", "PLAYER_NAME"]].drop_duplicates()

    # Load learned blend weights
    blend_weights = joblib.load(BLEND_WEIGHTS_FILE)

    # Load on/off effects
    onoff_df = joblib.load(ONOFF_FILE)

    # Sigma map for probability calc (still using model residuals)
    sigma_map = dict(zip(target_cols, sigma))
    sigma_map["PRA"] = sqrt(
        sigma_map["PTS"]**2 + sigma_map["REB"]**2 + sigma_map["AST"]**2
    )
    sigma_map["PR"] = sqrt(
        sigma_map["PTS"]**2 + sigma_map["REB"]**2
    )
    sigma_map["PA"] = sqrt(
        sigma_map["PTS"]**2 + sigma_map["AST"]**2
    )
    sigma_map["RA"] = sqrt(
        sigma_map["REB"]**2 + sigma_map["AST"]**2
    )

    print("Interactive NBA prop calculator (learned weights + on/off + historical combos) is ready.")
    print("Type 'q' at the player prompt to quit.\n")

    while True:
        player_name = input("Enter player name (or 'q' to quit): ").strip()
        if player_name.lower() == "q":
            print("Goodbye!")
            break
        if player_name == "":
            print("Please enter a non-empty name.")
            continue

        try:
            latest = load_latest_row_for_player(player_name)
        except ValueError as e:
            print(f"  Error: {e}")
            continue

        team = latest.get("TEAM", latest.get("TEAM_ABBREVIATION", "UNK"))
        opp_team = latest.get("OPP_TEAM", "UNK")
        player_id = latest.get("PLAYER_ID", None)

        home_flag = latest.get("HOME", 1)
        try:
            home_flag_num = int(home_flag)
        except (TypeError, ValueError):
            home_flag_num = 1
        vs_symbol = "vs" if home_flag_num == 1 else "@"

        print(f"\nContext matchup (from latest game in data): {team} {vs_symbol} {opp_team}")
        print(f"Latest game date in data for this player: {latest['GAME_DATE'].date()}")

        # ----- On/Off: ask which teammates are OUT -----
        print("\nList teammates who are OUT for this game (comma-separated names).")
        print("  Example: Giannis Antetokounmpo, Khris Middleton")
        out_raw = input("  Teammates OUT (blank = none): ").strip()
        out_names = []
        if out_raw != "":
            out_names = [s.strip() for s in out_raw.split(",") if s.strip()]

        onoff_adj = {k: 0.0 for k in ["PTS", "REB", "AST", "FG3M", "MIN_float"]}
        if player_id is not None and out_names:
            print("\nComputing on/off-based adjustments...")
            onoff_adj = get_onoff_adjustments(team, player_id, out_names, df_players, onoff_df)

            # Clamp minutes adjustment so it can't go crazy
            max_delta_min = 12.0  # max +/- 12 minutes from on/off logic
            onoff_adj["MIN_float"] = max(-max_delta_min,
                                         min(max_delta_min, onoff_adj["MIN_float"]))

            # Also compute real-game combo splits for these OUT teammates
            combo_delta, n_off_combo = get_historical_combo_effects(
                team, player_id, out_names, df_games, df_players, min_games=5
            )
            if combo_delta is not None:
                print(
                    f"    [Hist] Found {n_off_combo} games where these teammates were OUT. "
                    f"Using combo splits to refine adjustments."
                )
                # Blend on/off effects and historical combo effects (50/50)
                alpha = 0.5
                for key in ["PTS", "REB", "AST", "FG3M", "MIN_float"]:
                    onoff_val = onoff_adj.get(key, 0.0)
                    combo_val = combo_delta.get(key, 0.0)
                    onoff_adj[key] = (1 - alpha) * onoff_val + alpha * combo_val
            else:
                print("    [Hist] Not enough historical games with this combo OUT to use direct splits.")
        else:
            if not out_names:
                print("  No teammates marked OUT → no on/off adjustments applied.")

        # -------- Optional extra manual % tweaks (on top of on/off) --------
        scoring_pct = 0.0  # affects PTS & FG3M
        reb_pct = 0.0      # affects REB
        ast_pct = 0.0      # affects AST
        expected_min = None

        print("\nDo you want to add EXTRA manual adjustments on top? (e.g., you think usage changes more)")
        ans = input("  Type 'y' to add manual tweaks, or just Enter to skip: ").strip().lower()

        # Build feature vector for the model
        x = latest[feature_cols_model].copy()

        if ans == "y":
            raw_min = input("  Expected minutes for next game (blank = use baseline + on/off effect): ").strip()
            if raw_min != "":
                try:
                    expected_min = float(raw_min)
                    x["MIN_float"] = expected_min
                except ValueError:
                    print("    Couldn't parse minutes, leaving MIN_float as default.")
                    expected_min = None

            print("\n  Per-stat % adjustments (on top of on/off).")
            print("  (Examples: 15 = +15%, -10 = -10%. Leave blank = 0.)")

            raw_scoring = input("    EXTRA scoring adjustment % (PTS & 3PM): ").strip()
            if raw_scoring != "":
                try:
                    scoring_pct = float(raw_scoring) / 100.0
                except ValueError:
                    print("      Couldn't parse scoring %, using 0.")
                    scoring_pct = 0.0

            raw_reb = input("    EXTRA rebounding adjustment % (REB): ").strip()
            if raw_reb != "":
                try:
                    reb_pct = float(raw_reb) / 100.0
                except ValueError:
                    print("      Couldn't parse rebounding %, using 0.")
                    reb_pct = 0.0

            raw_ast = input("    EXTRA playmaking adjustment % (AST): ").strip()
            if raw_ast != "":
                try:
                    ast_pct = float(raw_ast) / 100.0
                except ValueError:
                    print("      Couldn't parse assist %, using 0.")
                    ast_pct = 0.0

        # Model prediction (base, no injury yet)
        x = pd.to_numeric(x, errors="coerce")
        X_input = x.to_frame().T.to_numpy(dtype=float)
        y_pred = model.predict(X_input)[0]
        proj_model = dict(zip(target_cols, y_pred))

        # Apply on/off additive adjustments first
        proj_model["PTS"]  += onoff_adj["PTS"]
        proj_model["REB"]  += onoff_adj["REB"]
        proj_model["AST"]  += onoff_adj["AST"]
        proj_model["FG3M"] += onoff_adj["FG3M"]

        # Apply extra manual % adjustments on top (if any)
        proj_model["PTS"]  *= (1.0 + scoring_pct)
        proj_model["FG3M"] *= (1.0 + scoring_pct)
        proj_model["REB"]  *= (1.0 + reb_pct)
        proj_model["AST"]  *= (1.0 + ast_pct)

        # Archetype + similar-player baselines
        cluster_means, nn_means = compute_cluster_and_similarity_baselines(
            latest, df_games, profiles_bundle, top_k=10
        )

        # Blend using learned weights per stat
        blended_proj = {}
        for stat in STAT_COLS:
            base_w = blend_weights.get(stat, [1.0, 0.0, 0.0])  # [model, cluster, nn]
            w_model, w_cluster, w_nn = base_w

            components = []
            components.append((proj_model[stat], w_model))

            if cluster_means is not None and stat in cluster_means and not pd.isna(cluster_means[stat]):
                components.append((cluster_means[stat], w_cluster))

            if nn_means is not None and stat in nn_means and not pd.isna(nn_means[stat]):
                components.append((nn_means[stat], w_nn))

            w_sum = sum(w for _, w in components)
            if w_sum == 0:
                blended_value = proj_model[stat]
            else:
                blended_value = sum(v * w for v, w in components) / w_sum

            blended_proj[stat] = blended_value

        if player_id is not None:
            df_player_hist = df_games[
                (df_games["TEAM"] == team)
                & (df_games["PLAYER_ID"] == player_id)
                & (df_games["MIN_float"].notna())
            ].sort_values("GAME_DATE")
            recent = df_player_hist.tail(10)
            if not recent.empty:
                recent_min = recent["MIN_float"].mean()
            else:
                recent_min = latest.get("MIN_float", np.nan)
        else:
            recent_min = latest.get("MIN_float", np.nan)

        if not pd.isna(recent_min):
            base_min = float(recent_min) + onoff_adj["MIN_float"]
        else:
            base_min = np.nan

        if expected_min is not None:
            predicted_min = expected_min
        else:
            predicted_min = base_min

        if not pd.isna(predicted_min):
            predicted_min = max(10.0, min(44.0, predicted_min))

        # We'll still use the latest game's minutes for per-minute FGA
        latest_min = latest.get("MIN_float", np.nan)

        fga_last = latest.get("FGA", np.nan)
        if not pd.isna(fga_last) and not pd.isna(latest_min) and latest_min > 0:
            fga_per_min = fga_last / latest_min
            projected_fga = (
                fga_per_min * predicted_min if not pd.isna(predicted_min) else np.nan
            )
        else:
            projected_fga = np.nan

        fg_pct_last = latest.get("FG_PCT", np.nan)
        fg3_pct_last = latest.get("FG3_PCT", np.nan)

        potential_reb = blended_proj["REB"] * 1.8
        potential_ast = blended_proj["AST"] * 1.7

        blended_proj["PRA"] = blended_proj["PTS"] + blended_proj["REB"] + blended_proj["AST"]
        blended_proj["PR"]  = blended_proj["PTS"] + blended_proj["REB"]
        blended_proj["PA"]  = blended_proj["PTS"] + blended_proj["AST"]
        blended_proj["RA"]  = blended_proj["REB"] + blended_proj["AST"]

        # -------- Print projections & extra stats --------
        print(f"\nFinal projections for {player_name}'s 'next game' "
              f"(model + archetypes + similar players + on/off injuries + historical combos):")

        if not pd.isna(predicted_min):
            print(f"  MIN: {predicted_min:.1f}")
        else:
            print("  MIN: (no minutes info available)")

        if not pd.isna(projected_fga):
            print(f"  FGA: {projected_fga:.1f}")
        else:
            print("  FGA: (no FGA baseline available)")

        if not pd.isna(fg_pct_last):
            print(f"  FG%: {fg_pct_last * 100:.1f}% (recent baseline)")
        else:
            print("  FG%: (no recent FG% available)")

        if not pd.isna(fg3_pct_last):
            print(f"  3P%: {fg3_pct_last * 100:.1f}% (recent baseline)")
        else:
            print("  3P%: (no recent 3P% available)")

        print(f"  Potential REB (approx): {potential_reb:.1f}")
        print(f"  Potential AST (approx): {potential_ast:.1f}")

        for key in ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"]:
            print(f"  {key}: {blended_proj[key]:.1f}")

        # Ask for lines + odds
        lines = build_lines_interactively()
        if not lines:
            print("No lines entered. Back to player prompt.\n")
            continue

        print("\nProbability + EV estimates (approx, assuming normal errors):")
        for stat, cfg in lines.items():
            line = cfg["line"]
            odds_over = cfg["odds_over"]
            odds_under = cfg["odds_under"]

            if stat not in blended_proj:
                print(f"  [Warning] No projection for {stat}, skipping.")
                continue

            mean = blended_proj[stat]
            sig  = sigma_map.get(stat, None)
            if sig is None or sig == 0:
                print(f"  [Warning] No sigma for {stat}, skipping.")
                continue

            cdf_at_line = normal_cdf(line, mean, sig)
            p_under = cdf_at_line
            p_over  = 1 - cdf_at_line

            print(f"  {stat} line {line}:")
            print(f"    P(Under) ≈ {p_under:.1%}")
            print(f"    P(Over ) ≈ {p_over:.1%}")

            if odds_over is not None:
                profit_over = american_odds_to_profit_per_unit(odds_over)
                ev_over = p_over * profit_over - p_under * 1.0
                ev_over_pct = ev_over * 100.0
                print(f"    Over {line} at odds {odds_over}:")
                print(f"      EV ≈ {ev_over:.3f} units per 1 staked ({ev_over_pct:+.1f}% edge)")
            else:
                print("    (No OVER odds entered → Over EV not computed.)")

            if odds_under is not None:
                profit_under = american_odds_to_profit_per_unit(odds_under)
                ev_under = p_under * profit_under - p_over * 1.0
                ev_under_pct = ev_under * 100.0
                print(f"    Under {line} at odds {odds_under}:")
                print(f"      EV ≈ {ev_under:.3f} units per 1 staked ({ev_under_pct:+.1f}% edge)")
            else:
                print("    (No UNDER odds entered → Under EV not computed.)")

        print("\n---\n")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()