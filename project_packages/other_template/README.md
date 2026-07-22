# other_template

Input examples for every file are listed in `templates/README_ja.md`.
This project includes every input destination, including
`data/known/engineering_map_priors.yaml`.

This package is intentionally blank and is meant to be filled by the team.

## Primary entry point

- Profile: `project_packages/other_template/profile.yaml`

## Where to edit parameters

- Common settings: `profile.yaml`
- Route inputs: `data/route/*.csv`
- Weather inputs: `data/weather/*.csv`
- Race rules and schedule: `data/race/*.yaml`
- Vehicle and efficiency maps: `maps/*.csv`

Simulation outputs are versioned automatically when you change the profile and rerun.

## What must be replaced

- `data/route/route_waypoints.csv`
- `data/route/route_profile.csv`
- `data/route/speed_profile.csv`
- `data/weather/forecast_10min.csv`
- `data/race/control_stops.yaml`
- `data/race/drive_schedule.yaml`
- `maps/*.csv`
- `data/identification/identification_manifest.yaml`
- `data/identification/raw/observed_replay_log.csv`
- `model.*` and route-specific `mpc.*` values in `profile.yaml`

## PowerShell examples

```powershell
.\SolarSim.ps1 -Profile project_packages/other_template/profile.yaml -Action simulate
.\SolarSim.ps1 -Profile project_packages/other_template/profile.yaml -Mode live_wifi -Action up
python scripts\run_vehicle_identification.py --profile project_packages/other_template/profile.yaml
```

The package is not expected to run successfully until you fill the blank inputs. The identification command expects measured or theory-grounded maps in `maps/*.csv` and a normalized replay log in `data/identification/raw/observed_replay_log.csv`.
