# ソーラーEMS操作チュートリアル

このチュートリアルは、空パッケージから本番起動直前までのファイル関係と操作順を、
同梱された合成データで安全に確認するためのものです。実車、外部API、ROS 2、GPU、
Slurm、UDP送信は使用しません。

## 重要な区別

- `tutorial_pass: true` は教材を最後まで実行できたことだけを示します。
- `operational_adoption_pass` は常に `false` です。
- GPU CEM、mesh convergence、独立validation、promotionは本番未昇格のためダミーです。
- ダミーを通常実行すると終了コード2で安全停止します。`--tutorial` のときだけ教材成果物を作ります。

## 最短実行

```powershell
.\Tutorial.ps1 -Action init
.\Tutorial.ps1 -Action run-all
.\Tutorial.ps1 -Action status
```

結果は `outputs/tutorial/`、作業projectは `project_packages/tutorial_work/` に作られます。

## 段階実行

|順番|入力するコマンド|実際に動くプログラム|確認する成果物|
|---:|---|---|---|
|0|`.\Tutorial.ps1 -Action init`|`scripts/tutorial_mode.py initialize()`|`outputs/tutorial/00_init/tutorial_initialized.json`|
|1|`.\Tutorial.ps1 -Action step -Step inventory`|`scripts/tutorial_mode.py stage_inventory()`|`01_inventory/input_inventory.json`|
|2|`.\Tutorial.ps1 -Action step -Step identify`|合成ログ専用 `stage_identify()`|`02_identification/tutorial_fit_summary.json` とYAML|
|3|`.\Tutorial.ps1 -Action step -Step weather`|`stage_weather()`|`03_weather/weather_gate.json`|
|4|`.\Tutorial.ps1 -Action step -Step plan`|`release_placeholder.py` のtutorial契約と `stage_plan()`|`04_plan/tutorial_speed_policy.csv`|
|5|`.\Tutorial.ps1 -Action step -Step simulate`|教材用簡易エネルギーreplay `stage_simulate()`|`05_simulation/latest_simulation_run.json` とtrace CSV|
|6|`.\Tutorial.ps1 -Action step -Step preflight`|`stage_preflight()`|`06_preflight/tutorial_preflight.json`|
|7|`.\Tutorial.ps1 -Action step -Step live-dry-run`|`stage_live_dry_run()`|`07_live_dry_run/sample_packets.jsonl`|

各コマンドの後に次を実行すると完了状況を確認できます。

```powershell
.\Tutorial.ps1 -Action status
```

## 同梱データ

`tutorial/assets/tutorial_project/` には、次の合成データが揃っています。

- 走行ログ、battery pulse、rest OCV、panel sweep、根拠manifest
- route profile、waypoints、speed limit
- 時系列天候、drive schedule、control stop
- drive/regen効率、Rint、OCV、panel、MPPT map
- 車両、PV、battery、MPCの教材用profile
- 既知定数YAML、商品諸元台帳、センサ・校正台帳

`init` はこの原本を `project_packages/tutorial_work/` へコピーします。原本を直接変更しません。

## 本番未昇格ダミー

本番昇格前のプログラム一覧は `config/release_feature_status.yaml` にあります。例えば通常実行は安全停止します。

```powershell
python scripts\gpu_upper_policy_search.py
# exit code 2
```

教材では次のように入出力契約だけ確認できます。

```powershell
python scripts\gpu_upper_policy_search.py `
  --tutorial `
  --output outputs\tutorial\placeholder_example.json
```

生成JSONには必ず `operational: false` と `adoption_allowed: false` が入ります。

## チュートリアル削除と空状態への復元

```powershell
.\Tutorial.ps1 -Action reset
```

削除対象は `project_packages/tutorial_work/` と `outputs/tutorial/` だけです。
`project_packages/bwsc2027_template/`、`project_packages/other_template/`、教材原本は残ります。
したがって `MPCEMS_base` は再び車両値未入力の空パッケージ状態になります。
YATA版では、チュートリアル開始前のMLE15同梱状態へ戻ります。

## 実運用へ進む前に

実運用では教材成果物を一つも流用せず、実車ログ、独立holdout、実測地点の過去天候、
製品仕様、試験根拠、次大会route/schedule/forecastを新規projectへ投入します。
未昇格機能が本物の実装へ置換され、独立validation、mesh convergence、full replay、
通信安全試験、shadow road test、二者承認を通るまでは `live_wifi` を車両指令へ接続しません。

PDF版は `docs/tutorial/solar_mpc_tutorial_ja.pdf` です。
