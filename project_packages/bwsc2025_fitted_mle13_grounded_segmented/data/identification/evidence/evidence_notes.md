# BWSC2025 evidence bundle

## この bundle の目的

- 実走 replay fit を、単なる時系列再生ではなく、資料に基づく拘束付き同定へ拡張する。
- grounded base map の出典、実レース停車イベント、終端 SoC 根拠、counterfactual 仮説を同じ場所で管理する。
- 将来の別車両でも同じ manifest 形式を流用できるようにする。

## 今回追加した主要根拠

- `BWSC2025 時系列別メモ.pdf`
  - Control stop と trouble stop の開始/終了時刻、実距離、理由。
  - Day2 MPPT かしめ不良、Day4 低 SoC 停車、Day5 追加朝充電、Day6 電装トラブル停止、2831km リタイア位置。
- `BWSC2025バッテリーSoC推測.pdf`
  - 25s6p, 33Ah, 約3011Wh の電池構成。
  - 積算電流法と放電曲線法の 2 系統 SoC 推定。
- `報告会資料_2025_山下将矢.pptx`
  - Day2 損失 880Wh、Day4/5/6 の反実仮想、control stop 上屋開閉による 1211.511Wh ギャップ。
  - 2831km 時点の残エネルギー整理と 2961km までの単純推定。

## grounded map provenance

- 現在の grounded base map provenance は `data/identification/evidence/grounded_map_sources.yaml` に保持。
- ここではその provenance を identification manifest から直接参照できるようにしている。

## inventory

- 抽出済みファイル inventory: `data/identification/evidence/document_inventory.json`

## package reform の意味

1. `data/identification/raw/` は観測時系列そのものを置く。
2. `data/identification/evidence/` は根拠文書・イベント・終端アンカー・counterfactual を置く。
3. `identification_manifest.yaml` は上記両者を結ぶ入口になる。
4. `run_vehicle_identification.py` は event / terminal anchor / grounded provenance を summary/report へ残す。
