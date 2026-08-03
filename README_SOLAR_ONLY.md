# ソーラーカー専用パッケージ

PASSO・燃料計・磁気カプラ系を除外し、ソーラーカーEMSの同定、事前シミュレーション、ROS 2ライブ運用、記録、表示を残した配布版です。

## 現在の車両モデル

- 研究評価入口: `project_packages/bwsc2025_fitted_mle35_expanded_grade_single_source/profile.yaml`
- OCV・Rint 20図監査: `docs/OCV_Rint_complete_visual_report.html`
- バッテリー同定手順: `docs/battery_ecm_release_guide_ja.md`
- 空の新車両雛形: `project_packages/bwsc2027_template/profile.yaml`

MLE35は旧MLE15より履歴再現誤差を改善していますが、独立した休止OCV・サブ秒パルス・複数SoC・複数温度のYATA実パック試験がありません。プロファイルは `research_only_not_pulse_certified`、`production_live_allowed: false` です。旧MLE15の速度計画、有限格子証明、adoption gateをMLE35へ継承していません。

## 基本コマンド

```powershell
# ビルド
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 -Action build

# MLE35研究用オフライン再生
powershell -ExecutionPolicy Bypass -File .\SolarSim.ps1 `
  -Action simulate `
  -Profile project_packages/bwsc2025_fitted_mle35_expanded_grade_single_source/profile.yaml

# 独立rest/pulseからバッテリーECMを同定
python scripts/fit_battery_ecm_from_pulses.py `
  --rest-csv <battery_rest.csv> `
  --pulse-csv <battery_pulse.csv> `
  --output-dir <battery_ecm_run>

# パッケージ監査
python scripts/audit_solar_package.py
python -m pytest -q
```

本番 `live` / `live_wifi` は、バッテリー物理ゲート、独立full replay、通信、SILS、shadow走行、preflightがすべて合格した別の昇格済みプロファイルだけで起動してください。

## 配布版の再生成

```powershell
python scripts/create_solarcar_only_package.py --force
python scripts/create_solarcar_blank_package.py --force
```

生成器はMLE35研究成果物と根拠ファイルの自己完結性を検証します。外部絶対パス、欠落マップ、本番許可への誤変更、物理ゲートtrueへの誤変更があれば停止します。
