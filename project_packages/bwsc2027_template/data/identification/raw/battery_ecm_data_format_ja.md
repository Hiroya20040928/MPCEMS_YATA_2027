# バッテリー OCV・R0・1-RC 同定データ仕様

この入力は、CSVの1行目をヘッダー、2行目以降をデータ行とするUTF-8 CSVです。単位は列名に従い、欠損値、桁区切り、結合セル、説明行を入れません。放電電流を正、充電電流を負とします。

## battery_rest.csv

12列は battery_rest_template.csv のヘッダーと完全に一致させます。

- rest_id: 休止試験を一意に識別する文字列。
- split: 試験前に固定した train または validation。同じ試験を両方へ入れません。
- soc_reference: 0から1の独立SoC。モデル推定SoCや電圧逆引きSoCは禁止です。
- temp_c: pack代表温度 [degC]。
- rest_duration_sec: 電流遮断後の連続休止時間 [s]。既定1800秒以上。
- rest_voltage_v: 休止終了時のpack端子電圧 [V]。
- rest_current_a: 休止終了時のpack電流 [A]。既定で絶対値0.25 A以下。
- rest_voltage_slope_uv_per_s: 休止末尾の事前宣言区間を直線回帰した電圧傾き [uV/s]。既定で絶対値10 uV/s以下。
- soc_reference_method: coulomb_counted_from_full、gravimetric_capacity、independent_calibrated_bms、known_charge_state のいずれか。
- current_accuracy_a, voltage_accuracy_v: 校正証明または計測器仕様に基づく正の絶対精度。
- source_file: 改変前計測ファイルの相対パス。

## battery_pulse.csv

15列は battery_pulse_template.csv のヘッダーと完全に一致させます。

- test_id: 一つの休止・電流ステップ・緩和系列を一意に識別する文字列。
- split: 試験前に固定した train または validation。
- time_s: 当該試験内の単調増加時刻 [s]。
- step_start_time_s: 電流指令を切り替えた正確な時刻 [s]。同一test_id内では同じ値。
- phase: ステップ前は pre_rest、通電中は pulse、遮断後は post_rest。
- current_a: 同期されたpack電流 [A]。放電正、充電負。
- voltage_v: 電流と同時計測したpack端子電圧 [V]。
- temp_c, soc_reference, soc_reference_method, current_accuracy_a, voltage_accuracy_v, source_file: 休止CSVと同じ定義。
- pre_rest_duration_sec: パルス直前の連続休止時間 [s]。
- pre_rest_voltage_slope_uv_per_s: パルス直前の休止末尾電圧傾き [uV/s]。

最初のpulse標本はステップ開始後0.25秒以内とします。同定器は最初の1点を直接 -DeltaV/DeltaI へ置き換えず、全波形をR0 + 1-RCへ非負同時適合してt=0+へ外挿します。5秒周期の走行ログや負荷時放電曲線はR0同定入力にできません。

R0,totalのSoC方向と温度方向の勾配は、既定では事前に固定しません。高SoCでの上昇・低下を含め、観測された形状を独立holdoutで判定します。既定の実運用範囲0.05から0.95に対し、trainは各端から0.05以内まで、validationは下端・上端それぞれ0.10幅に最低1試験を配置します。二次フィットはtrain範囲外へ外挿せず、SoC・温度とも最寄りの学習端点を一定保持します。上下端holdoutを通らないmapは昇格しません。方向制約CLIは物理法則を証明するものではなく、特定仮説との比較診断専用です。

## 実行

```powershell
python scripts\fit_battery_ecm_from_pulses.py `
  --rest-csv data\identification\raw\battery_rest.csv `
  --pulse-csv data\identification\raw\battery_pulse.csv `
  --output-dir outputs\identification\battery_ecm
```

終了コード0かつ battery_ecm_identification_summary.json の gate_pass が true の場合だけ実運用候補にできます。holdout誤差は入力した計測精度から伝播した不確かさで正規化されます。失敗を閾値緩和で隠さず、試験または計測精度を改善してください。
