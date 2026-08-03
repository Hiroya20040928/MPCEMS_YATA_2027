# バッテリーECM同定・監査・昇格ガイド

## 1. この手順の目的

この手順は、負荷時電圧から擬似OCVを作り、OCV勾配を内部抵抗へ置き換える旧近似を廃止し、次の量を別々の観測から同定します。

    Vterm(t) = OCV(z,T) - I(t) R0(z,T) - V1(t) - I(t) Rline
    dV1/dt = -V1 / tau(z,T) + R1(z,T) I(t) / tau(z,T)

- OCV(z,T): 十分な休止後の平衡電圧。
- R0(z,T): 電流ステップ直後の瞬時抵抗。
- R1(z,T), tau(z,T): 緩和波形を表す1-RC分極項。
- Rline: 配線、接点、保護素子を含む直列項。

高SoCで抵抗が上がるか下がるかは、既定では式へ埋め込みません。独立holdoutの高SoC試験で決めます。

## 2. 入力ファイル

CSVはUTF-8、1行目ヘッダー、2行目以降データ、桁区切りなし、SI単位です。詳細な列契約は templates/identification/battery_ecm_data_format_ja.md にあります。

1. battery_rest.csv: 独立SoC基準、温度、30分以上の休止、休止末尾電圧と勾配。
2. battery_pulse.csv: 0.25秒以内の最初の標本を含む、休止・パルス・緩和の全波形。
3. split: 試験取得前またはモデル閲覧前にtrainとvalidationへ固定します。
4. source_file: 改変前ファイルを必ず記録し、同じ試験をtrainとvalidationへ重複させません。

Baseの雛形は以下です。

- project_packages/bwsc2027_template/data/identification/raw/battery_rest_template.csv
- project_packages/bwsc2027_template/data/identification/raw/battery_pulse_template.csv

入力時は _template を外したファイル名で同じディレクトリに置きます。

## 3. 同定

    $PROFILE = "project_packages/bwsc2027_template/profile.yaml"
    $RAW = "project_packages/bwsc2027_template/data/identification/raw"
    $OUT = "project_packages/bwsc2027_template/outputs/identification"

    python scripts/run_identification_pipeline.py `
      --profile_yaml $PROFILE `
      --input_dir $RAW `
      --output_dir $OUT

バッテリーだけを単独で再計算する場合は次を使います。

    python scripts/fit_battery_ecm_from_pulses.py `
      --rest-csv "$RAW/battery_rest.csv" `
      --pulse-csv "$RAW/battery_pulse.csv" `
      --output-dir "$OUT/battery_ecm"

主要生成物は次です。

- battery_ecm_identification_summary.json: 全チェック、誤差、証拠範囲、採否。
- OCV、R0、R1、tauのCSV: シミュレータへ昇格する候補マップ。
- HTML図表: train/validation、SoC・温度カバレッジ、波形残差。

終了コードが非0、または gate_pass: false なら不採用です。閾値だけを緩和して合格にしません。

## 4. 20図の総合監査

Base未同定状態:

    python scripts/generate_ocv_rint_complete_visual_report.py `
      --profile project_packages/bwsc2027_template/profile.yaml `
      --output-html docs/OCV_Rint_complete_visual_report.html `
      --package-label MPCEMS_base

YATA MLE35状態:

    $PKG = "project_packages/bwsc2025_fitted_mle35_expanded_grade_single_source"
    $RUN = "$PKG/outputs/identification/runs/mle35_expanded_grade_single_source_ultra_v1"

    python scripts/generate_ocv_rint_complete_visual_report.py `
      --profile "$PKG/profile.yaml" `
      --base-rint-csv "$PKG/outputs/identification/grounded_base_maps/Rint_T_by_soc_grounded.csv" `
      --fit-summary-yaml "$RUN/bwsc2025_fitted_mle35_expanded_grade_single_source_generic_fit_summary.yaml" `
      --replay-csv "$RUN/replay_validation_battery_conditioned.csv" `
      --output-html docs/OCV_Rint_complete_visual_report.html `
      --package-label "MPCEMS_YATA_2027 MLE35"

HTMLと同じ場所にJSON監査結果も生成されます。図が20枚あることだけでは合格になりません。JSONの証拠フラグ、独立holdout、物理ゲートを確認します。

## 5. 昇格条件

次のすべてが必要です。

1. rest試験とpulse試験が独立SoC基準を持つ。
2. 運用SoC両端と運用温度範囲をtrainが覆う。
3. SoC上下端を含むvalidationがtrainから独立している。
4. OCV、R0、全パルス波形の誤差が計測不確かさ基準を満たす。
5. 学習範囲外を二次式で外挿せず、端点保持を使う。
6. 車両走行holdout、終端SoC、終端電圧、エネルギー窓の全ゲートを満たす。
7. SILS、通信試験、shadow走行、preflightを通過する。

MLE35 YATAパッケージは走行再現を改善していますが、1から4を満たすYATA実パック試験が未提出です。そのため研究評価用のままです。Baseはすべて未入力なので、さらに明確に template_unidentified です。
