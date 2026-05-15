# NBA Player Prop Model

Python scripts for building NBA player/team features, training player prop models, and generating player prop EV boards.

## Setup

```powershell
pip install -r requirements.txt
```

Create a local `.env` file or set the environment variable directly:

```powershell
$env:ODDS_API_KEY="your_odds_api_key_here"
```

Do not commit your real API key.

## Rebuild Pipeline

Run this from the project root:

```powershell
python update_all.py
```

Then generate a fresh EV board:

```powershell
python build_player_ev_board.py
```

## Notes

Generated files in `data/`, model artifacts, cache files, and local secrets are ignored by git. Rebuild them locally with the scripts above.
