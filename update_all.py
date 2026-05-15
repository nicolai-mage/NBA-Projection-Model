"""
Run the full data + feature update pipeline in order.

Steps:
  1) download_data.py          -> refresh raw player/team gamelogs for all seasons
  2) build_team_features.py    -> rebuild team_features_all.csv
  3) build_player_dataset.py   -> rebuild player_features_all.csv
  4) build_player_profiles.py  -> rebuild player_profiles.joblib
  5) compute_on_off_effects.py -> rebuild on_off_effects.joblib
  6) train_weight_blender.py   -> retrain blend weights for model/archetype/NN mix
  7) (optional) train_player_model.py -> retrain the XGB model itself

Run this from the nba_model folder with your nbaenv activated:
    conda activate nbaenv
    python update_all.py
"""

import subprocess
import sys
import os
from pathlib import Path

# Order matters
SCRIPTS = [
    "download_data.py",
    "build_team_features.py",
    "build_game_odds_csv.py",   # <-- NEW: pulls Vegas game odds into game_odds.csv
    "build_player_dataset.py",
    "build_player_profiles.py",
    "compute_on_off_effects.py",
    "train_weight_blender.py",
    "train_player_model.py",    # if you want daily retrain; else comment out
]

def run_step(script_name: str):
    print("\n" + "=" * 60)
    print(f"Running step: {script_name}")
    print("=" * 60)

    result = subprocess.run([sys.executable, script_name])
    if result.returncode != 0:
        print(f"\n[ERROR] {script_name} exited with code {result.returncode}.")
        sys.exit(result.returncode)

def main():
    # Ensure we’re in the project root (same folder as this file)
    here = Path(__file__).resolve().parent
    os.chdir(here)

    print("Starting full NBA model update pipeline...\n")
    for script in SCRIPTS:
        run_step(script)

    print("\nAll steps completed successfully.")
    print("You can now run build_player_ev_board.py to generate a fresh EV board.")

if __name__ == "__main__":
    main()