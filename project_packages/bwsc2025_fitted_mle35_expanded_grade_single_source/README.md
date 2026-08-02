# BWSC2025 YATA MLE35 研究評価パッケージ

このディレクトリは、BWSC2025実走行ログ、経路対応気象、イベント注釈、
仕様書・試験由来の基礎マップを用いて作成したMLE35モデルの再現用パッケージです。
公開版の旧MLE15を、ローカルで評価された
`mle35_expanded_grade_single_source_ultra_v1`へ更新しています。

## リリース判定

**状態は`research_only_not_pulse_certified`です。本番live運用には使用できません。**

MLE35は履歴再現誤差を改善していますが、YATA実パックについて、独立した休止OCV、
サブ秒電流パルス、複数SoC、複数温度を組み合わせた同一試験データがありません。
MLE35で試したRint形状補正は証拠ゲートで不採用となり、採用Rint面は従来の
grounded base mapを引き継いでいます。したがって、走行ログに条件付けた再現性能と、
内部抵抗面の物理的同定済みという主張は分けて扱います。

`profile.yaml`には次の安全設定があります。

```yaml
meta:
  release_status: research_only_not_pulse_certified
  production_live_allowed: false
simulation:
  require_model_validation_gate: true
identification:
  battery_ecm:
    physical_gate_pass: false
    release_action: block_production_live
```

## MLE35の採用値

| 項目 | 採用値 |
|---|---:|
| 車両質量 | 235.000 kg |
| CdA | 0.111167 m2 |
| Crr | 0.006262 |
| 補機電力 | 21.021 W |
| 公称電池エネルギー | 3011.000 Wh |
| 公称容量 | 33.000 Ah |
| Rint倍率 | 0.900000 |
| 配線抵抗 | 0.008289 ohm |
| 分極抵抗 | 0.084252 ohm |
| 分極時定数 | 73.595072 s |

## 再現誤差

| 評価 | 電力RMSE | 電圧RMSE |
|---|---:|---:|
| vehicle clean replay | 201.344 W | 1.754 V |
| measured-PV conditional replay | 201.344 W | 0.968 V |
| route-weather end-to-end replay | 246.088 W | 2.113 V |

条件付きリプレイの2830.689 km終端SoC誤差は`+0.006821`です。一方で、
同点の条件付き電圧誤差は`+1.574442 V`であり、設定された`0.5 V`ゲートを
満たしません。vehicle電圧、end-to-end電力・電圧、終端値なども全ゲート合格では
ありません。RMSEが改善したことだけを理由に本番昇格してはいけません。

## 主要ファイル

| ファイル | 役割 |
|---|---|
| `profile.yaml` | MLE35採用係数、採用マップ、入力、ゲート |
| `data/identification/identification_manifest.yaml` | 実走行ログ、イベント、根拠資料の接続 |
| `outputs/identification/grounded_base_maps/` | 仕様書・試験から作成した補正前マップ |
| `outputs/identification/runs/mle35_expanded_grade_single_source_ultra_v1/adopted_maps/` | MLE35採用マップ |
| `.../replay_validation_battery_conditioned.csv` | 条件付きリプレイの行別残差 |
| `.../*_generic_fit_summary.yaml` | 係数、RMSE、holdout、採否の機械可読要約 |
| `docs/OCV_Rint_complete_visual_report.html` | リポジトリ直下に生成する20図監査レポート |

## 再生成コマンド

リポジトリ直下で実行します。

```powershell
$PKG = "project_packages/bwsc2025_fitted_mle35_expanded_grade_single_source"
$RUN = "$PKG/outputs/identification/runs/mle35_expanded_grade_single_source_ultra_v1"

python scripts/generate_ocv_rint_complete_visual_report.py `
  --profile "$PKG/profile.yaml" `
  --base-rint-csv "$PKG/outputs/identification/grounded_base_maps/Rint_T_by_soc_grounded.csv" `
  --fit-summary-yaml "$RUN/bwsc2025_fitted_mle35_expanded_grade_single_source_generic_fit_summary.yaml" `
  --replay-csv "$RUN/replay_validation_battery_conditioned.csv" `
  --output-html "docs/OCV_Rint_complete_visual_report.html" `
  --package-label "MPCEMS_YATA_2027 MLE35"
```

新しい独立バッテリー試験を取得した後は、テンプレートの列契約に従って、
正のpack-level 1-RC ECMを同定します。

```powershell
python scripts/fit_battery_ecm_from_pulses.py `
  --rest-csv "<battery_rest.csv>" `
  --pulse-csv "<battery_pulse.csv>" `
  --output-dir "<battery_ecm_run>"

python scripts/generate_battery_ecm_current_evidence_report.py `
  --fit-summary "<battery_ecm_run>/battery_ecm_fit_summary.json" `
  --output-html "<battery_ecm_run>/battery_ecm_evidence_report.html"
```

試験データ形式は
`templates/identification/battery_ecm_data_format_ja.md`を参照してください。
物理ゲートと独立検証ゲートがすべて合格するまでは、`live`または`live_wifi`を
本番車両へ接続しないでください。
