# 全入力雛形セット

`input_template_manifest.yaml`に、本パッケージへ同梱すべき全雛形を列挙しています。
CSVはUTF-8、comma区切り、1行目header、2行目からdata、単位行なしです。
`REPLACE_ME`と例示値は必ず実車・部品・大会条件の値へ置換してください。

車両projectは雛形を手作業で複製せず、次で作成します。

```powershell
.\SolarSim.ps1 -Action project-init `
  -ProjectName MY_CAR `
  -VehicleId CAR-001 `
  -ProjectTemplate bwsc2027_template `
  -ProjectTimezone Australia/Darwin `
  -EventStartUtc 2027-08-24T22:30:00Z `
  -RaceKm 3035.5

.\SolarSim.ps1 -Action readiness `
  -Profile project_packages/MY_CAR/profile.yaml `
  -ReadinessPhase all
```

作成直後の終了コード2は未入力を正しく検出した結果です。
`outputs/readiness/latest_project_readiness.md`を上から解消してください。

|投入先|使用する雛形|
|---|---|
|`data/known/vehicle_parameters.yaml`|`vehicle_parameters_template.yaml`|
|`data/known/component_catalog.csv`|`component_catalog_template.csv`|
|`data/known/sensor_catalog.csv`|`sensor_catalog_template.csv`|
|`data/known/engineering_map_priors.yaml`|`engineering_map_priors_template.yaml`|
|`data/identification/identification_manifest.yaml`|`identification_manifest_template.yaml`|
|`data/identification/raw/*`|`identification/`以下のCSV雛形|
|`data/route/route_waypoints.csv`|`route_waypoints_template.csv`|
|`data/route/route_profile.csv`|`route_profile_template.csv`|
|`data/route/speed_profile.csv`|`speed_profile_template.csv`|
|`data/weather/forecast_10min.csv`|`forecast_10min_template.csv`又は距離grid版|
|`data/race/control_stops.yaml`|`control_stops_template.yaml`|
|`data/race/drive_schedule.yaml`|`drive_schedule_template.yaml`|
|`live.sils_replay.csv_path`|`historical_sils_replay_template.csv`|
|`maps/*`|各map template|
|Raspberry Pi `/etc/mpcems/rpi_gateway.yaml`|`rpi_gateway_template.yaml`|

完全なディレクトリ骨格は`project_packages/bwsc2027_template/`又は
`project_packages/other_template/`から`project-init`が非破壊生成します。個別雛形は列や形式の確認用で、
空project内の同名ファイルも削除せず使用します。距離依存予報は、全時刻に同一の
距離gridを持つ完全なtime--distance直積でなければなりません。
