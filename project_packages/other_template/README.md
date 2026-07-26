# other_template

Input examples for every file are listed in `templates/README_ja.md`.
This project includes every input destination, including
`data/known/engineering_map_priors.yaml`.

This package is intentionally blank and is meant to be filled by the team.

## Primary entry point

Do not edit this master template directly. Create an isolated project first:

```powershell
.\SolarSim.ps1 -Action project-init `
  -ProjectName MY_CAR `
  -VehicleId CAR-001 `
  -ProjectTemplate other_template `
  -ProjectTimezone Asia/Tokyo `
  -EventStartUtc 2027-01-01T00:00:00Z `
  -RaceKm 1000
```

- Profile: `project_packages/MY_CAR/profile.yaml`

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
$P = "project_packages/MY_CAR/profile.yaml"
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase known
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase identify
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase plan
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase race
.\SolarSim.ps1 -Profile $P -Action simulate
python scripts\run_vehicle_identification.py --profile $P
```

The project is not expected to pass readiness until you fill the blank inputs.
Each result is saved under `outputs/readiness/`. The identification command expects
measured or theory-grounded maps in `maps/*.csv` and a normalized replay log in
`data/identification/raw/observed_replay_log.csv`.
