from nba_api.stats.endpoints import PlayerGameLogs, TeamGameLogs
from pathlib import Path
import pandas as pd
import time
from requests.exceptions import ReadTimeout, RequestException

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

#  Seasons you want
SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]


def fetch_with_retry(endpoint_cls, desc, max_retries=3, **kwargs) -> pd.DataFrame:
    """
    Call an nba_api endpoint with simple retry logic for timeouts.
    """
    for attempt in range(1, max_retries + 1):
        try:
            print(f"{desc} (attempt {attempt}/{max_retries})...")
            obj = endpoint_cls(**kwargs)
            df = obj.get_data_frames()[0]
            return df
        except ReadTimeout:
            print(f"   Timeout on {desc}. Waiting 30 seconds then retrying...")
            time.sleep(30)
        except RequestException as e:
            print(f"   Request error on {desc}: {e}. Waiting 30 seconds then retrying...")
            time.sleep(30)

    raise RuntimeError(f"Failed to fetch {desc} after {max_retries} attempts.")


def main():
    player_dfs = []
    team_dfs = []

    for season in SEASONS:
        print(f"\n=== Season {season} ===")
        season_tag = season.replace("-", "_")

        player_path = DATA_DIR / f"player_gamelogs_{season_tag}.csv"
        team_path = DATA_DIR / f"team_gamelogs_{season_tag}.csv"

        # ---- ALWAYS REFRESH PLAYER LOGS FROM API ----
        df_p = fetch_with_retry(
            PlayerGameLogs,
            f"PLAYER logs for {season}",
            season_nullable=season,
        )
        df_p["SEASON"] = season
        df_p.to_csv(player_path, index=False)
        print(f"Saved fresh {player_path}")

        player_dfs.append(df_p)

        # ---- ALWAYS REFRESH TEAM LOGS FROM API ----
        df_t = fetch_with_retry(
            TeamGameLogs,
            f"TEAM logs for {season}",
            season_nullable=season,
        )
        df_t["SEASON"] = season
        df_t.to_csv(team_path, index=False)
        print(f"Saved fresh {team_path}")

        team_dfs.append(df_t)

    # Combine all seasons from the freshly-downloaded per-season CSVs
    df_players_all = pd.concat(player_dfs, ignore_index=True)
    df_players_all.to_csv(DATA_DIR / "player_gamelogs_all.csv", index=False)
    print("Saved data/player_gamelogs_all.csv")

    df_teams_all = pd.concat(team_dfs, ignore_index=True)
    df_teams_all.to_csv(DATA_DIR / "team_gamelogs_all.csv", index=False)
    print("Saved data/team_gamelogs_all.csv")

    print("\nFinished downloading and combining seasons.")


if __name__ == "__main__":
    main()