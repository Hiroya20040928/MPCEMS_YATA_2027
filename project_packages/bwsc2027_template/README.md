# BWSC 2027 空プロジェクト

個別入力の記入例はリポジトリ直下の`templates/README_ja.md`を参照します。
このprojectには`data/known/engineering_map_priors.yaml`を含む全入力先があります。

このディレクトリは未入力状態です。`profile.yaml`の`REPLACE_ME`、ゼロのmodel値、空CSV、空drive windowが残る限り、本番起動gateは必ず失敗します。ゼロやtutorial値を実車値として流用しないでください。

最初にリポジトリ直下の日本語取扱説明書 `docs/operations/mpcems_product_manual_ja.pdf` と詳細版 `docs/operations/README_ja.md` を読みます。

投入順序は次のとおりです。

1. `data/known/vehicle_parameters.yaml`へ既知定数、誤差、出典IDを入力します。
2. `component_catalog.csv`と`sensor_catalog.csv`へ商品諸元と計測系を登録します。
3. `data/identification/raw/observed_replay_log.csv`へ契約どおりの実測を入れます。
4. `maps/`へ測定または根拠付きmapを入れ、evidence YAMLへ出典を記録します。
5. MLEと独立validationを通したprofileだけを次工程へ渡します。
6. `data/route/`、`data/weather/`、`data/race/`を大会資料から作成します。
7. plan/race入力gateを通します。

```powershell
$P = "project_packages/bwsc2027_template/profile.yaml"
python scripts\validate_operational_inputs.py --profile $P --phase identify
python scripts\run_vehicle_identification.py --profile $P --quality ultra --output-tag fit_001
python scripts\validate_operational_inputs.py --profile $P --phase plan
python scripts\run_speed_policy_cem.py --profile $P --output-dir outputs\cem\run_001
powershell -File .\SolarSim.ps1 -Action race-check -Profile $P
```

`config/release_feature_status.yaml`のplaceholderが必要な工程は、本番未昇格です。終了コード2を回避したり、dummy成果物を承認証明として使用したりしないでください。
