# BWSC 2027 空プロジェクト

個別入力の記入例はリポジトリ直下の`templates/README_ja.md`を参照します。
このprojectには`data/known/engineering_map_priors.yaml`を含む全入力先があります。

このディレクトリは未入力状態です。`profile.yaml`の`REPLACE_ME`、ゼロのmodel値、空CSV、空drive windowが残る限り、本番起動gateは必ず失敗します。ゼロやtutorial値を実車値として流用しないでください。

最初にリポジトリ直下の日本語取扱説明書 `docs/operations/mpcems_product_manual_ja.pdf` と詳細版 `docs/operations/README_ja.md` を読みます。

このtemplate自体へ直接入力せず、次で車両専用projectを作ります。同名フォルダは上書きされません。

```powershell
.\SolarSim.ps1 -Action project-init `
  -ProjectName MY_CAR `
  -VehicleId CAR-001 `
  -EventName "BWSC 2027" `
  -ProjectTimezone Australia/Darwin `
  -EventStartUtc 2027-08-24T22:30:00Z `
  -RaceKm 3035.5
```

投入順序は次のとおりです。

1. `data/known/vehicle_parameters.yaml`へ既知定数、誤差、出典IDを入力します。
2. `component_catalog.csv`と`sensor_catalog.csv`へ商品諸元と計測系を登録します。
3. `data/identification/raw/observed_replay_log.csv`へ契約どおりの実測を入れます。
4. `maps/`へ測定または根拠付きmapを入れ、evidence YAMLへ出典を記録します。
5. MLEと独立validationを通したprofileだけを次工程へ渡します。
6. `data/route/`、`data/weather/`、`data/race/`を大会資料から作成します。
7. plan/race入力gateを通します。

```powershell
$P = "project_packages/MY_CAR/profile.yaml"
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase known
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase identify
python scripts\run_vehicle_identification.py --profile $P --quality ultra --output-tag fit_001
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase plan
python scripts\run_speed_policy_cem.py --profile $P --output-dir outputs\cem\run_001
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase race
powershell -File .\SolarSim.ps1 -Action race-check -Profile $P
```

`outputs/readiness/latest_project_readiness.md`に現在の阻害項目が日本語で保存されます。
`config/release_feature_status.yaml`のplaceholderが必要な工程は、本番未昇格です。終了コード2を回避したり、dummy成果物を承認証明として使用したりしないでください。
