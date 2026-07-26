# MPCEMS 導入・同定・大会運用取扱説明書

文書版: 1.0 / 対象: `MPCEMS_YATA_2027` および `MPCEMS_base`

## 1. 製品の役割と安全上の制限

MPCEMSは、実測データから車両エネルギーモデルを同定し、ルート・天候・競技規則を予測して、ドライバーへ推奨速度を表示するエネルギーマネジメントパッケージです。**スロットル、ブレーキ、操舵を直接作動させる装置ではありません。** 車両側の独立した安全回路、法規、ドライバー判断が常に優先します。

本書でいう「入力gate合格」は、形式と設定の整合を確認したという意味です。モデル精度、通信安全、車両安全の実証を意味しません。`config/release_feature_status.yaml` のダミー機能が一つでも必要な工程では、本番昇格は未完了です。ダミーは通常実行で終了コード2を返し、成功を偽装しません。

## 2. サポートする一貫運用

1. `project-init`で空パッケージから車両projectを非破壊生成する。
2. 使用部品、既知定数、センサ校正を登録する。
3. 実車走行ログと独立した過去気象を投入する。
4. 入力gateを通してからMLE同定する。
5. 独立holdout、過去走行full replay、残差、終端SoCを評価する。
6. 次大会のroute note、規則、停止点、予報を投入する。
7. CPU CEMで候補速度列を作る。
8. 厳密replayとmesh convergenceで候補を昇格する。
9. PC、伴走車Raspberry Pi、車両表示器を接続する。
10. 一括起動、静止通信試験、空転試験、明示armを行う。
11. GPSと実車速度の開始quorumで自動的にRACINGへ遷移する。
12. 夜間、停止地点、通信断、telemetry異常では自動的に推奨速度をゼロにする。

現releaseでは 1--7 と安全なlive骨格を収録します。独立validation/promotion、厳密mesh/GPU acceptance、実ハードウェアHILは安全停止型ダミーです。したがって、これらが昇格されるまでは本番採用gateは閉じています。

## 3. ディレクトリ

全入力の独立雛形、記入例、投入先対応表は`templates/README_ja.md`にあります。
同梱漏れは`templates/input_template_manifest.yaml`と自動テストで検出します。

|場所|利用者が入れるもの|プログラムが作るもの|
|---|---|---|
|`data/known/`|既知定数、部品、センサ校正|なし|
|`data/identification/raw/`|実測走行CSV|正規化ログは同定run内|
|`data/identification/evidence/`|出典、イベント、終端SoC証拠|検査結果|
|`data/route/`|waypoint、勾配、速度制限|必要に応じてroute profile|
|`data/weather/`|過去気象または大会予報|runtime更新予報|
|`data/race/`|走行時間、停止地点|なし|
|`maps/`|実測・諸元・同定済みmap|候補map|
|`outputs/`|入れない|すべての成果物|

入力と出力を混在させないでください。CSVをExcelで保存する場合もUTF-8 CSV（カンマ区切り）を選び、日時の自動変換を無効にします。

### 3.1 車両projectの初期化

フォルダを手作業で複製するとprofile内の車両ID、timezone、開始UTC、出力名を
変更し忘れるため、必ず次のコマンドを使用します。

```powershell
.\SolarSim.ps1 -Action project-init `
  -ProjectName MY_CAR `
  -VehicleId CAR-001 `
  -ProjectTemplate bwsc2027_template `
  -EventName "BWSC 2027" `
  -ProjectTimezone Australia/Darwin `
  -EventStartUtc 2027-08-24T22:30:00Z `
  -RaceKm 3035.5
```

`ProjectName`は英数字で始まる2から64文字の英数字、`_`、`-`だけを使用します。
同名projectが存在すると何も変更せず終了コード2になります。成功時は
`project_manifest.yaml`、設定済み`profile.yaml`、全入力雛形、初回
`outputs/readiness/`が生成されます。初回readinessの`gate_pass: false`は、
未入力をfail-closedで列挙した正常状態です。

## 4. 全CSV共通規則

- 文字コードはUTF-8。BOMは許容します。
- 区切りは半角カンマ。小数点は`.`。桁区切りカンマは禁止です。
- **1行目が列名、2行目からデータ**です。タイトル行、説明行、単位行を挿入しません。
- 列名は大文字小文字を含めて契約どおりにします。列の順序は任意です。
- 必須セルは空欄、`-`、`N/A`、`null`を禁止します。
- 時刻は例 `2027-08-22T22:30:00Z` のRFC3339 UTCです。ローカル時刻を直接入れません。
- 行は時刻または距離の昇順。同一時刻・同一距離を重複させません。
- SI単位を基本とし、列名に指定された`km/h`、`km`、`W`などだけ例外とします。
- 正式な機械契約は `config/operational_data_contracts.yaml` です。

形式検査:

```powershell
$P = "project_packages/MY_CAR/profile.yaml"
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase known
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase identify
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase plan
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase race
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase sils
```

終了コード0かつ`gate_pass: true`だけが合格です。終了コード2では次工程へ進みません。
JSONと日本語Markdownは車両projectの`outputs/readiness/`へ時刻付きで保存され、
`latest_project_readiness.*`が最新を指します。未知諸元は`value: null`、
`uncertainty: null`、`source_id: unknown:<理由>`とし、推測のゼロ値を作りません。

## 5. 実車走行ログ契約

ファイル: `data/identification/raw/observed_replay_log.csv`。最低300行、中央値2秒以下を標準とします。

|必須列|型・単位|意味|
|---|---|---|
|`time_utc`|UTC文字列|センサ時刻。厳密昇順|
|`s_km`|float km|同じ走行開始点からの距離|
|`speed_kmh`|float km/h|車両速度|
|`slope_pct`|float %|進行方向の勾配|
|`headwind_archive_ms`|float m/s|正が向かい風|
|`GHI_archive`|float W/m2|走行地点・時刻の独立気象|
|`Tamb_archive_C`|float degC|外気温|
|`solar_power_w_obs`|float W|MPPT後の実測PV電力|
|`battery_current_a`|float A|放電を正とする|
|`battery_voltage_v`|float V|pack端子電圧|
|`dt_sec`|float s|前行からの時間幅。0より大きく5以下|

推奨列は`lat,lon,battery_power_w_obs,route_heading_deg,exclude_*`です。電流符号、電力符号、時刻基準は途中で変えません。logger再起動点はイベント注記に記録します。

## 6. 既知定数と商品諸元

`data/known/vehicle_parameters.yaml`へ値、1標準偏差、出典IDを入力します。不明値は`null`であり、ゼロを「不明」の代用にしません。`component_catalog.csv`は部品番号、メーカー、型番、数量、datasheet名、revision、取得URL、確認日時を1部品1行で記録します。`sensor_catalog.csv`は各ログ列のセンサ、単位、sample rate、UTC同期方法、校正ファイル、有効範囲を記録します。

弱電消費は走行、停止、夜間、通信、MPPT停止など状態別に実測します。単一の推測値で固定せず、ログで識別できる状態名を残してください。datasheetはライセンス上再配布できない場合があるため、実ファイルをprivate evidence保管庫へ置き、catalogにはhashとrevisionを記録します。

## 7. Route、予報、競技規則の契約

`route_waypoints.csv`: `lat,lon,dist_km`。2行以上、距離は非減少。曲率が大きい箇所、分岐、停止点の前後は点を増やし、通常100 m以下を推奨します。

`route_profile.csv`: `dist_km,slope_pct`。距離は厳密昇順。原DEMより細かい精度を主張せず、橋・トンネル・GPS不良区間を注記します。

`speed_profile.csv`: `dist_km,v_max_kmh`。法定、競技、車両の上限の最小値を入力します。

`forecast_10min.csv`: `time,GHI,Tamb_C,Tcell_C,headwind_ms`。UTC厳密昇順、中央値10分以下。時刻×距離gridを使う場合は各時刻に同じ`route_progress_km`または`s_km`gridを持たせ、全時刻と全距離の直積を欠損なく作ります。予報開始はrace開始前、終了は予想finish後まで確保します。

`drive_schedule.yaml`: `deny_by_default: true`を必須とし、許可時間だけを`drive_windows`または`daily_windows`へ列挙します。`control_stops.yaml`: 各停止を`s_km,dwell_sec,label,window_open_utc,window_close_utc`で記録します。

## 8. Map契約

`ocv_soc_curve.csv`だけは長形式`SOC,OCV`です。他のmapは、左上セルを空欄、1行目を第2軸、1列目を第1軸、内部を値とする矩形CSVです。軸は厳密昇順、値は有限数、最低2×2点です。効率は0より大きく1以下、抵抗はohmで正値です。外挿を避けるため、実戦で使用する速度、torque、温度、SoC領域を覆ってください。

Mapの各根拠は`data/identification/evidence/grounded_map_sources.yaml`へ、測定装置、試験日、試験条件、datasheet revision、作成script、hashとともに登録します。

## 9. 一からの完全な実行順序

以下は環境構築から大会停止までの時系列です。途中を飛ばしません。

|順|操作|動く主プログラム|確認する成果物|
|---:|---|---|---|
|1|repository取得|`git`|commit ID|
|2|WSL/ROS準備|`scripts/bootstrap_ubuntu_humble.sh`|ROS 2環境|
|3|build|`SolarSim.ps1 -Action build`|`install/`|
|4|空project作成|`SolarSim.ps1 -Action project-init` → `create_vehicle_project.py`|`project_manifest.yaml`、初回readiness|
|5|部品登録|利用者編集|`data/known/*`|
|6|センサ校正登録|利用者編集|`sensor_catalog.csv`|
|7|既知入力gate|`SolarSim.ps1 -Action readiness -ReadinessPhase known`|readiness JSON/Markdown|
|8|静止/走行計測|車両logger|raw log|
|9|過去気象取得|未昇格dummy `enrich_replay_weather_components.py`|ここで本番工程停止|
|10|識別CSV作成|利用者/正規化adapter|`observed_replay_log.csv`|
|11|identify入力gate|`SolarSim.ps1 -Action readiness -ReadinessPhase identify`|readiness JSON/Markdown|
|12|基礎map生成|`run_identification_pipeline.py`|map候補|
|13|MLE fit|`run_vehicle_identification.py`|tag付きrun|
|14|残差監査|未昇格dummy `audit_identification_residuals.py`|ここで本番工程停止|
|15|独立validation|未昇格dummy `check_model_validation_gate.py`|ここで本番工程停止|
|16|promotion|未昇格dummy `promote_identification_run.py`|canonical profile|
|17|過去full replay|`solar_sim.py`|summary/detail/report|
|18|精度report|`generate_fit_fullsim_report.py`|RMSE/energy/terminal report|
|19|route note転記|利用者編集|route CSV|
|20|schedule/stops転記|利用者編集|race YAML|
|21|大会予報取得|`fetch_weather_forecast.py`|forecast CSV|
|22|plan入力gate|`SolarSim.ps1 -Action readiness -ReadinessPhase plan`|readiness JSON/Markdown|
|23|CPU CEM候補|`run_speed_policy_cem.py`|`CEM_CANDIDATE_ONLY.json`|
|24|候補比較|未昇格dummy `validate_gpu_upper_policy_candidates.py`|ここで本番工程停止|
|25|mesh convergence|未昇格dummy `run_upper_mesh_convergence.py`|ここで本番工程停止|
|26|acceptance/promotion|未昇格dummy `generate_gpu_acceptance_report.py`|approved profile|
|27|ラズパイ設定|`rpi_usb_gateway.py --check`|config gate|
|28|ラズパイservice導入|`templates/rpi/install_gateway.sh`|systemd service|
|29|車両表示器導入|ESP32 referenceまたは認定adapter|local watchdog|
|30|race入力gate|`SolarSim.ps1 -Action readiness -ReadinessPhase race`と`race-check`|readiness、`race_input_gate.json`|
|31|一括起動|`SolarSim.ps1 -Action race-up`|DISARMED stack|
|32|通信確認|ROS topics/dashboard|fresh telemetry|
|33|静止試験|推奨速度0を確認|PREFLIGHT/SAFE_ZERO|
|34|空転試験|車輪を回す|距離は0のまま|
|35|二者確認後arm|`SolarSim.ps1 -Action race-arm`|ARMED|
|36|実車発進|GPS+速度quorum|RACING|
|37|競技中監視|supervisor/MPC/logger|speed advisory/log|
|38|finish/緊急停止|`race-disarm`後`stop`|FINISHED/zero/closed logs|

## 10. 主要コマンド

```powershell
.\SolarSim.ps1 -Action project-init -ProjectName MY_CAR -VehicleId CAR-001
$P = "project_packages/MY_CAR/profile.yaml"
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action build
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase known
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase identify
python scripts\run_vehicle_identification.py --profile $P --quality ultra --output-tag fit_YYYYMMDD
python scripts\solar_sim.py --profile_yaml $P
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action forecast -Profile $P
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase plan
python scripts\run_speed_policy_cem.py --profile $P --output-dir outputs\cem\run_001
.\SolarSim.ps1 -Action readiness -Profile $P -ReadinessPhase race
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action race-check -Profile $P
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action race-up -Profile $P
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action race-arm -Profile $P
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action race-disarm -Profile $P
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Mode live_wifi -Action stop -Profile $P
```

## 11. Raspberry PiとPCの接続

推奨固定IPはPC `192.168.50.10`、Pi `192.168.50.20`、車両表示器 `192.168.50.21`です。PiはUSB Ethernet gadgetまたは専用Ethernet adapterでPCへ接続します。USB serial deviceは`/dev/ttyUSB0`ではなく`/dev/serial/by-id/...`を指定します。

車両からPiへの各行はJSON Lines v2です。必須keyは`type,protocol_version,session_id,sequence,ts_unix,speed_kmh,soc,batt_current_a,batt_voltage_v,lat,lon`です。行末はLF、1行1JSON、最大4096 byte、最低1 Hzです。Piは不正行を破棄し、PC UDPが途切れると200 msごとにsafe-zeroをシリアルへ送ります。

```bash
sudo bash templates/rpi/install_gateway.sh
sudo editor /etc/mpcems/rpi_gateway.yaml
/opt/mpcems/.venv/bin/python scripts/rpi_usb_gateway.py --config /etc/mpcems/rpi_gateway.yaml --check
sudo systemctl enable --now mpcems-gateway
systemctl status mpcems-gateway
journalctl -u mpcems-gateway -f
```

## 12. 状態機械と異常時動作

|状態|推奨速度|距離更新|意味|
|---|---:|---:|---|
|PREFLIGHT|0|停止|未arm|
|DEGRADED|0|走行開始後は保持可|telemetry/preflight異常|
|SCHEDULED_STOP|0|停止|夜間またはdwell中|
|ARMED|0|停止|開始GPS・速度quorum待ち|
|RACING|MPC安全処理後|有効|通常走行|
|FINISHED|0|停止|race距離到達|

安全指令経路は`/planner/speed_cmd` → `speed_command_bridge_node` → `/vehicle/speed_cmd_kmh` → `telemetry_text_bridge_node` → Pi/表示器の一本だけです。監督permitは1秒、MPC入力は3秒、PC安全指令は1秒、車両側は2.5秒を超えるとゼロです。

## 13. 当日チェックリスト

- 承認済みprofileのcommit、hash、operator、reviewerを紙にも記録した。
- PC/Pi/表示器の時計、UTC、固定IP、電源、予備ケーブルを確認した。
- `race-check`が0で終了した。
- 起動直後がPREFLIGHT、速度0、距離0である。
- 通信を切ると2.5秒以内に表示推奨速度が0になる。
- 車輪空転だけでは距離が進まない。
- GPSを開始点外へ置いた状態ではRACINGにならない。
- drive window外とcontrol stop中は0になる。
- driverが推奨速度を無視しても車両安全を損なわない。
- 監督者とoperatorの二者でarmした。

## 14. チュートリアル

実車を接続せず、`Tutorial.ps1 -Action init`、`run-all`、`status`の順に実行します。成果物は`outputs/tutorial/`で段階ごとに確認できます。終了後に`Tutorial.ps1 -Action reset`を実行すると、教材作業projectと教材成果物だけが削除され、空テンプレートへ戻ります。詳細は`docs/tutorial/solar_mpc_tutorial_ja.pdf`です。

## 15. トラブル時

終了コード2は故障ではなくgate拒否です。出力JSONの`errors`を上から直します。通信断時に速度が0にならない、距離が静止試験で進む、未知送信元を受理する、drive window外でpermitが出る場合は、その場で`race-disarm`、`stop`、車両側独立停止を行い、本番使用を中止してください。
