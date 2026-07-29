# BWSC2025 タイムトラベルSILS実習プロジェクト

個別入力ファイルの独立雛形と記入例は`templates/README_ja.md`、同梱一覧は
`templates/input_template_manifest.yaml`にあります。

このディレクトリは `other_template` を複製した空プロジェクトから作られています。担当者が工程を一つずつ手作業で実行し、各工程の入力、実行プログラム、生成物、合否を確認するためのものです。一括自動実行コマンドは用意していません。

完全版取扱説明書は `docs/operations/bwsc2025_time_travel_sils_manual_ja.pdf` です。

## 重要な再現範囲

- 実測時刻、GPS、距離、速度、電流、電圧、PV、気象を実機と同じUDP受信経路へ入力します。
- BWSC2025ログに実測スロットル開度はありません。MPCが再計算した指令と実測速度軌跡を比較しますが、「実際と同じスロットル」の再現とは呼びません。
- `soc_pred` は回顧モデル値であり実測SoCではありません。画面とマニフェストに出典を表示します。
- 1倍再生は2025-08-23から2025-08-29までの夜間を含む実時間運転です。短時間試験ではコピーしたプロファイルの `start_row`、`stop_after_rows`、`replay_rate` を担当者が変更します。
- SILS送信先は起動ファイル内で `127.0.0.1` に固定され、実車IPへ送信しません。

## 手作業の実行順

以下はリポジトリ直下のPowerShellで、上から順に一つずつ実行します。

### 1. 既知データを確認する

編集対象:

- `data/known/vehicle_parameters.yaml`
- `data/known/component_catalog.csv`
- `data/known/engineering_map_priors.yaml`

CSVは1行目が列名、2行目からデータ、UTF-8、カンマ区切り、小数点はピリオド、単位行なしです。未知値を0で埋めてはいけません。

```powershell
python scripts\stage_bwsc2025_time_travel.py accept-known
```

実行プログラム: `scripts/stage_bwsc2025_time_travel.py`

生成物: `outputs/workflow/known_data_accepted.json`

### 2. 同定初期値用マップを作る

```powershell
python scripts\build_prior_maps_from_known_data.py `
  --project project_packages\bwsc2025_time_travel_sils
```

実行プログラム: `scripts/build_prior_maps_from_known_data.py`

生成物: `maps/prior/*.csv`、`outputs/workflow/prior_map_manifest.json`

`operationally_validated` は必ず `false` です。このマップだけで本番へ進めません。

### 3. 既知定数を新しいプロファイルへ反映する

```powershell
python scripts\apply_known_parameters_to_profile.py `
  --profile project_packages\bwsc2025_time_travel_sils\profile.yaml `
  --known project_packages\bwsc2025_time_travel_sils\data\known\vehicle_parameters.yaml `
  --output project_packages\bwsc2025_time_travel_sils\profile_known.yaml
```

実行プログラム: `scripts/apply_known_parameters_to_profile.py`

生成物: `profile_known.yaml`。CdAとCrrは未同定のままです。

### 4. ルートノートと正規化ルートを投入する

```powershell
python scripts\stage_bwsc2025_time_travel.py route
```

生成物: `data/route/bwsc2025_*.csv`、`docs/source/2025_route_notes.pdf`

原本SHA-256と、終端勾配欠測1セルの補間処理は `outputs/workflow/staging_manifest.json` に記録されます。

### 5. 2025年の計画気象と独立観測気象を投入する

```powershell
python scripts\stage_bwsc2025_time_travel.py weather
```

生成物: `data/weather/bwsc2025_*.csv`

現在の予報APIを2025年時刻で呼ぶことはしません。保存済みの当時データを仮想時刻ごとに選択します。

### 6. 大会走行時間帯と停止点を投入する

```powershell
python scripts\stage_bwsc2025_time_travel.py race-rules
```

生成物: `data/race/bwsc2025_actual_*.yaml`

### 7. 特権情報であるBWSC2025実走ログを投入する

```powershell
python scripts\stage_bwsc2025_time_travel.py privileged-log
python scripts\validate_historical_replay_input.py `
  --profile project_packages\bwsc2025_time_travel_sils\profile_reference_sils.yaml `
  --output project_packages\bwsc2025_time_travel_sils\outputs\workflow\replay_input_gate.json
```

生成物: `data/privileged/*.csv`、`replay_input_gate.json`

合格条件: `gate_pass=true`。`exact_throttle_replay_supported=false` はデータ限界の明示であり、軌跡再生ゲートとは別項目です。

### 8. MLE候補を作る

```powershell
$TAG = "bwsc2025_rehearsal_" + (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
python scripts\validate_operational_inputs.py `
  --profile project_packages\bwsc2025_time_travel_sils\profile_known.yaml `
  --phase identify `
  --output project_packages\bwsc2025_time_travel_sils\outputs\workflow\identify_input_gate.json
python scripts\run_vehicle_identification.py `
  --profile project_packages\bwsc2025_time_travel_sils\profile_known.yaml `
  --quality ultra `
  --output-tag $TAG
```

実行プログラム: `scripts/run_vehicle_identification.py`

生成物: `outputs/identification/runs/$TAG/` 以下の候補プロファイル、マップ、残差、TeX/PDF報告書。

このリリースの汎用昇格プログラムは意図的なfail-closedダミーです。候補は自動で本番プロファイルになりません。

### 9. 公開済み参照フィットを比較用に投入する

```powershell
python scripts\stage_bwsc2025_time_travel.py reference-fit
python scripts\validate_operational_inputs.py `
  --profile project_packages\bwsc2025_time_travel_sils\profile_reference_sils.yaml `
  --phase race `
  --output project_packages\bwsc2025_time_travel_sils\outputs\workflow\reference_race_gate.json
```

この工程は手順8の結果を隠れて置換するものではなく、既存MLE15参照結果との比較線です。

### 10. CEM速度計画候補を作る

```powershell
python scripts\run_speed_policy_cem.py `
  --profile project_packages\bwsc2025_time_travel_sils\profile_reference_sils.yaml `
  --output-dir project_packages\bwsc2025_time_travel_sils\outputs\cem_candidate
```

生成物: `cem_candidate_speed_policy.csv`、HTML、CSV、JSON。`CEM_CANDIDATE_ONLY.json`の`operationally_accepted`は必ず`false`です。

### 11. オフラインフルシミュレーションを実行する

```powershell
.\SolarSim.ps1 -Action simulate `
  -Profile project_packages/bwsc2025_time_travel_sils/profile_reference_sils.yaml
```

生成物: CSV、1 Hz詳細CSV、上位計画、HTML、summary JSON。完走、SoC、予測実行差を担当者が確認します。

### 12. SILS入力と全運用入力を検査する

```powershell
.\SolarSim.ps1 -Mode live_wifi_sils -Action sils-check `
  -Profile project_packages/bwsc2025_time_travel_sils/profile_reference_sils.yaml
```

生成物: `.run/sils_replay_input_gate.json`、`.run/sils_race_input_gate.json`

### 13. SILSスタックだけを起動する

```powershell
.\SolarSim.ps1 -Mode live_wifi_sils -Action sils-up `
  -Profile project_packages/bwsc2025_time_travel_sils/profile_reference_sils.yaml
```

再生はまだ`PAUSED`です。ダッシュボードでルート、履歴UTC、通信状態を確認します。
上段の`PLAN`はMPC内部候補、`SEND`は安全ゲート後に実際の送信経路へ出る値です。
`PREFLIGHT`または`DEGRADED`では、`PLAN`が非ゼロでも`SEND=0.0`、`Permit=NO`、
`Command=SAFE_ZERO`でなければ先へ進みません。

### 14. レース監督を手動でアームする

```powershell
.\SolarSim.ps1 -Mode live_wifi_sils -Action race-arm `
  -Profile project_packages/bwsc2025_time_travel_sils/profile_reference_sils.yaml
```

速度、開始地点、テレメトリ鮮度、仮想時刻の走行許可時間帯がそろうまで指令許可は出ません。

### 15. 履歴テレメトリを手動で開始する

```powershell
.\SolarSim.ps1 -Mode live_wifi_sils -Action sils-start `
  -Profile project_packages/bwsc2025_time_travel_sils/profile_reference_sils.yaml
```

一時停止、再開、初期位置へ戻す操作:

```powershell
.\SolarSim.ps1 -Mode live_wifi_sils -Action sils-pause -Profile project_packages/bwsc2025_time_travel_sils/profile_reference_sils.yaml
.\SolarSim.ps1 -Mode live_wifi_sils -Action sils-start -Profile project_packages/bwsc2025_time_travel_sils/profile_reference_sils.yaml
.\SolarSim.ps1 -Mode live_wifi_sils -Action sils-reset -Profile project_packages/bwsc2025_time_travel_sils/profile_reference_sils.yaml
```

### 16. 終了する

```powershell
.\SolarSim.ps1 -Mode live_wifi_sils -Action race-disarm -Profile project_packages/bwsc2025_time_travel_sils/profile_reference_sils.yaml
.\SolarSim.ps1 -Mode live_wifi_sils -Action stop -Profile project_packages/bwsc2025_time_travel_sils/profile_reference_sils.yaml
```

### 17. 実習データを削除して空状態へ戻す

最初に必要な報告書とログを退避したことを担当者2名で確認します。その後に実行します。

```powershell
python scripts\stage_bwsc2025_time_travel.py reset
python scripts\stage_bwsc2025_time_travel.py status
```

投入データ、`maps/prior`、`maps/reference_fit`、生成物だけを削除します。入力テンプレート、既知データ記入例、プロファイル、取扱説明書は残ります。
