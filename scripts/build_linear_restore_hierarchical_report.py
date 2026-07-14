import argparse
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a PDF report for the hierarchical linear-restore SPD search."
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        required=True,
        help="Directory produced by run_linear_restore_hierarchical_spd_search.py",
    )
    return parser.parse_args()


def escape_tex(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("^", "\\^{}")
        .replace("~", "\\~{}")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def copy_if_exists(src: Path, dst: Path):
    if src.exists():
        shutil.copyfile(src, dst)


def main():
    args = parse_args()
    result_dir = args.result_dir.resolve()
    summary = json.loads((result_dir / "hierarchical_summary.json").read_text(encoding="utf-8"))
    selected_payload = json.loads((result_dir / "selected_final_payload.json").read_text(encoding="utf-8"))
    structured_manifest = json.loads((result_dir / "structured30_manifest.json").read_text(encoding="utf-8"))
    stage1_df = pd.read_csv(result_dir / "stage1_structured30_summary.csv")
    stage2_df = pd.read_csv(result_dir / "stage2_full_latent_summary.csv") if (result_dir / "stage2_full_latent_summary.csv").exists() else pd.DataFrame()

    selected_case = summary["selected_final_case"]
    selected_case_dir = result_dir / selected_case["case_label"]
    reference = summary.get("reference_current_best")
    full_manifest = json.loads((selected_case_dir / "full_latent_manifest.json").read_text(encoding="utf-8"))

    report_dir = result_dir
    copy_if_exists(selected_case_dir / "structured30_history.png", report_dir / "structured30_history.png")
    copy_if_exists(selected_case_dir / "full_latent_history.png", report_dir / "full_latent_history.png")
    copy_if_exists(selected_case_dir / "final_layout.png", report_dir / "final_layout.png")
    copy_if_exists(selected_case_dir / "final_stiffness_matrix.png", report_dir / "final_stiffness_matrix.png")
    copy_if_exists(selected_case_dir / "final_axis_responses.png", report_dir / "final_axis_responses.png")

    structured_rows_tex = "\n".join(
        f"{escape_tex(row['symbol'])} & {escape_tex(row['name'])} & {escape_tex(row['description'])} \\\\"
        for row in structured_manifest
    )
    full_rows_preview = "\n".join(
        f"{int(row['index'])} & {escape_tex(row['name'])} & {escape_tex(row['description'])} \\\\"
        for row in full_manifest["variables"][: min(18, len(full_manifest["variables"]))]
    )

    stage1_table = []
    for _, row in stage1_df.iterrows():
        stage1_table.append(
            f"{escape_tex(row['case_label'])} & {int(row['latent_dimension'])} & {float(row['score']):.3f} & {float(row['min_eigenvalue']):.6f} & {float(row['mean_linearity_r2']):.3f} & {float(row['mean_leakage_ratio']):.3f} & {int(row['negative_restore_count'])} \\\\"
        )
    stage1_table_tex = "\n".join(stage1_table)

    stage2_table_tex = ""
    if not stage2_df.empty:
        rows = []
        for _, row in stage2_df.iterrows():
            rows.append(
                f"{escape_tex(row['case_label'])} & {int(row['latent_dimension'])} & {float(row['score']):.3f} & {float(row['min_eigenvalue']):.6f} & {float(row['theta_axis_stiffness']):.6f} & {float(row['mean_linearity_r2']):.3f} & {float(row['mean_leakage_ratio']):.3f} & {int(row['negative_restore_count'])} \\\\"
            )
        stage2_table_tex = "\n".join(rows)

    reference_block = ""
    if reference is not None:
        reference_block = rf"""
\section*{{5. 現行 v3 balanced 解との比較}}
現行の比較基準解は
\texttt{{{escape_tex(reference['source_json'])}}}
であり，主要値は次の通りである。
\begin{{itemize}}
\item $\lambda_{{\min}}(\tilde{{K}}_s) = {float(reference['min_eigenvalue']):.9f}$
\item $\theta$ 軸剛性 = {float(reference['theta_axis_stiffness']):.9f}
\item $\theta$ 軸 $R^2$ = {float(reference['theta_axis_linearity_r2']):.6f}
\item 平均線形性 $R^2$ = {float(reference['mean_linearity_r2']):.6f}
\item 平均 leakage = {float(reference['mean_leakage_ratio']):.6f}
\item negative restore count = {int(reference['negative_restore_count'])}
\end{{itemize}}
したがって，ユーザー指摘どおり，これは \textbf{{まだ正定値ではない}}．
"""

    tex = rf"""
\documentclass[a4paper,11pt]{{article}}
\usepackage[margin=18mm]{{geometry}}
\usepackage{{fontspec}}
\usepackage{{xeCJK}}
\usepackage{{amsmath,amssymb,bm,mathtools}}
\usepackage{{graphicx}}
\usepackage{{booktabs,longtable,array}}
\usepackage{{float}}
\setmainfont{{Times New Roman}}
\setmonofont{{Consolas}}
\setCJKmainfont{{Yu Mincho}}
\setCJKmonofont{{Yu Gothic UI}}
\setlength{{\parskip}}{{0.38em}}
\setlength{{\parindent}}{{1em}}
\renewcommand{{\arraystretch}}{{1.18}}
\begin{{document}}

\begin{{center}}
{{\LARGE 線形復元磁気カプラ再探索報告}}\\[0.4em]
{{\large 正定値化の理論，30次元の意味，および hierarchical refinement の結果}}\\[0.3em]
2026-07-12
\end{{center}}

\section*{{1. 結論}}
ユーザー指摘の「現行解は失格」という判断は数値上正しい。
従来の比較基準解では
\[
\lambda_{{\min}}(\tilde{{K}}_s) < 0
\]
であり，局所正定値性が未達であった。
今回，30次元の structured search の後に full latent refinement を追加した結果，
選択解では
\[
\lambda_{{\min}}(\tilde{{K}}_s) = {float(selected_case['min_eigenvalue']):.9f} > 0
\]
を達成し，negative restore count も {int(selected_case['negative_restore_count'])} まで低下した。
ただし平均線形性 $R^2={float(selected_case['mean_linearity_r2']):.3f}$，平均 leakage $={float(selected_case['mean_leakage_ratio']):.3f}$ であり，
\textbf{{完全収束と呼べる段階ではまだない}}。正定値化は達成したが，直感的運搬インタフェースとして十分かどうかは引き続き未達である。

\section*{{2. 正定値化までの理論}}
相対状態を
\[
\bm{{q}} = \begin{{bmatrix}}x & y & \theta\end{{bmatrix}}^\top
\]
とし，外リングに作用する磁気一般化力を
\[
\bm{{g}}(\bm{{q}})=\begin{{bmatrix}}F_x(\bm{{q}}) & F_y(\bm{{q}}) & \tau(\bm{{q}})\end{{bmatrix}}^\top
\]
とする。
保存力としてポテンシャル $U(\bm{{q}})$ を用いれば，
\[
\bm{{g}}(\bm{{q}})=-\nabla U(\bm{{q}})
\]
である。復元一般化力を
\[
\bm{{r}}(\bm{{q}})=-\bm{{g}}(\bm{{q}})=\nabla U(\bm{{q}})
\]
と置くと，平衡点近傍では
\[
U(\bm{{q}})=U(\bm{{0}})+\frac{{1}}{{2}}\bm{{q}}^\top H \bm{{q}} + O(\|\bm{{q}}\|^3)
\]
より
\[
\bm{{r}}(\bm{{q}})=H\bm{{q}}+O(\|\bm{{q}}\|^2),
\qquad
H=-\left.\frac{{\partial \bm{{g}}}}{{\partial \bm{{q}}}}\right|_{{\bm{{q}}=\bm{{0}}}}.
\]
したがって，局所的にすべての方向へ戻るには，対称成分
\[
\tilde{{K}}_s=\frac{{1}}{{2}}(\tilde{{K}}+\tilde{{K}}^\top)
\]
が正定値，すなわち
\[
\lambda_{{\min}}(\tilde{{K}}_s)>0
\]
であることが必要である。

並進 [m] と回転 [rad] を同一空間で扱うため，コードでは
\[
S=\mathrm{{diag}}(5\ \mathrm{{mm}},\, 5\ \mathrm{{mm}},\, 10^\circ)
\]
を用い，
\[
\tilde{{q}}=S^{{-1}}q,\qquad \tilde{{r}}=S^\top r,\qquad \tilde{{K}}=S^\top H S
\]
と無次元化している。

\section*{{3. 30次元とは何か}}
今回の ``30次元'' は無限次元形状の完全記述ではなく，\textbf{{粗探索用の有限次元 parameterization}} である。
半リングの対称性を仮定し，磁石個別値ではなく位相・半径・角度・磁化角の低次調和成分で形状を表す。
したがって 30 次元は次の表で与えられる。

\begin{{longtable}}{{p{{18mm}}p{{44mm}}p{{96mm}}}}
\toprule
記号 & 変数名 & 内容 \\
\midrule
\endfirsthead
\toprule
記号 & 変数名 & 内容 \\
\midrule
\endhead
{structured_rows_tex}
\bottomrule
\end{{longtable}}

この 30 次元はあくまで粗探索であり，今回の最終 refinement ではさらに
\[
d_{{\mathrm{{full}}}} = 4 + 3\frac{{n_{{\mathrm{{in}}}}}}{{2}} + 3\frac{{n_{{\mathrm{{out}}}}}}{{2}}
\]
を用いた。選択ケースは $n_{{\mathrm{{in}}}}={int(selected_case['inner_count'])},\ n_{{\mathrm{{out}}}}={int(selected_case['outer_count'])}$ なので，
\[
d_{{\mathrm{{full}}}} = {int(selected_case['latent_dimension'])}
\]
である。これは各 mirrored magnet pair ごとに angle / radius / tilt を直接持たせたもので，30次元よりはるかに自由である。

\section*{{4. 数値最適化の流れ}}
探索アルゴリズムは reinforcement learning ではなく，\textbf{{CMA-ES}} である。
各世代 $g$ で
\[
z_i^{{(g)}} = m^{{(g)}} + \sigma^{{(g)}} C^{{(g)1/2}}\varepsilon_i,\qquad
\varepsilon_i\sim \mathcal{{N}}(0,I)
\]
をサンプルし，各候補を exact 磁力計算で評価する。
その評価値は
\[
J_{{\mathrm{{SPD}}}} = J_{{\mathrm{{lin}}}}
+ \alpha_1 \lambda_{{\min}}(\tilde{{K}}_s)
- \alpha_2 \max(0,-\lambda_{{\min}}(\tilde{{K}}_s))
+ \alpha_3 K_{{\theta\theta}}
+ \alpha_4 R^2_{{\theta}}
- \alpha_5 L_{{\theta}}
- \alpha_6 N_{{-}}
- \alpha_7 N_c
\]
のように，従来の線形復元 score に正定値化優先の補助項を足したものである。

今回は hierarchical に，
\begin{{enumerate}}
\item 30次元 structured latent でケース比較
\item 上位ケースのみを full latent ({int(selected_case['latent_dimension'])} 次元) に持ち上げて local refine
\end{{enumerate}}
とした。これは「最初から無限に自由度を増やせばよい」という考えを数値的に置き換えたものであり，
最初から高次元を全面探索すると exact 評価コストが極端に増えるため，この2段構えにした。

{reference_block}

\section*{{6. 今回の structured screen 結果}}
\begin{{center}}
\begin{{tabular}}{{lrrrrrr}}
\toprule
case & dim & score & min eig & mean $R^2$ & mean leak & neg restore \\
\midrule
{stage1_table_tex}
\bottomrule
\end{{tabular}}
\end{{center}}

ここで重要なのは，磁石を増やした `28x36x1` が自動的に良くなったわけではなく，
むしろ min eigenvalue は負になり，線形性も崩れた点である。
したがって，\textbf{{磁石個数を大量に増やすだけでは収束しない}}。

\section*{{7. Full latent refinement 結果}}
\begin{{center}}
\begin{{tabular}}{{lrrrrrrr}}
\toprule
case & dim & score & min eig & $K_{{\theta\theta}}$ & mean $R^2$ & mean leak & neg restore \\
\midrule
{stage2_table_tex}
\bottomrule
\end{{tabular}}
\end{{center}}

選択解の主要値は以下の通りである。
\begin{{itemize}}
\item case: \texttt{{{escape_tex(selected_case['case_label'])}}}
\item latent dimension: {int(selected_case['latent_dimension'])}
\item SPD-priority score: {float(selected_case['score']):.6f}
\item $\lambda_{{\min}}(\tilde{{K}}_s) = {float(selected_case['min_eigenvalue']):.9f}$
\item $\theta$ axis stiffness = {float(selected_case['theta_axis_stiffness']):.9f}
\item mean $R^2$ = {float(selected_case['mean_linearity_r2']):.6f}
\item mean leakage = {float(selected_case['mean_leakage_ratio']):.6f}
\item negative restore count = {int(selected_case['negative_restore_count'])}
\item contact count = {int(selected_case['contact_count'])}
\end{{itemize}}

\section*{{8. 解釈}}
今回の再探索で，少なくとも ``正定値に届いていないから失格'' という状態からは前進できた。
一方で，平均線形性や leakage はまだ十分ではなく，ユーザーが求める
「押し始めから中心を維持しながら運搬できる兆し」
を保証する段階ではない。
つまり，
\begin{{quote}}
正定値化はできた。しかし，それだけでは運搬インタフェースとして十分ではない。
\end{{quote}}
というのが今回の客観的結論である。

\section*{{9. Full latent 変数の例}}
full latent は変数数が多いため，ここでは先頭 18 項だけを示す。
\begin{{center}}
\begin{{tabular}}{{rll}}
\toprule
index & name & description \\
\midrule
{full_rows_preview}
\bottomrule
\end{{tabular}}
\end{{center}}
残りは \texttt{{full\_latent\_manifest.json}} に全列挙してある。

\section*{{10. 図}}
\begin{{figure}}[H]
\centering
\includegraphics[width=0.82\linewidth]{{structured30_history.png}}
\caption{{30次元 structured screen の履歴}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.82\linewidth]{{full_latent_history.png}}
\caption{{full latent refinement の履歴}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.60\linewidth]{{final_layout.png}}
\caption{{選択解の磁石配置}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.58\linewidth]{{final_stiffness_matrix.png}}
\caption{{選択解の scaled stiffness matrix}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.92\linewidth]{{final_axis_responses.png}}
\caption{{選択解の $x,y,\theta$ 軸応答}}
\end{{figure}}

\end{{document}}
"""

    tex_path = report_dir / "linear_restore_hierarchical_report_ja.tex"
    pdf_path = report_dir / "linear_restore_hierarchical_report_ja.pdf"
    md_path = report_dir / "linear_restore_hierarchical_report_ja.md"
    tex_path.write_text(tex, encoding="utf-8")

    md_lines = [
        "# 線形復元磁気カプラ再探索報告",
        "",
        f"- 選択ケース: `{selected_case['case_label']}`",
        f"- 選択 latent 次元: `{int(selected_case['latent_dimension'])}`",
        f"- 最小固有値: `{float(selected_case['min_eigenvalue']):.9f}`",
        f"- mean R2: `{float(selected_case['mean_linearity_r2']):.6f}`",
        f"- mean leakage: `{float(selected_case['mean_leakage_ratio']):.6f}`",
        f"- negative restore count: `{int(selected_case['negative_restore_count'])}`",
        "",
        "現行の v3 balanced 解は `min_eig < 0` であり失格だったが、今回の hierarchical refinement では `min_eig > 0` を達成した。",
        "ただし mean R2 と leakage はまだ不十分であり、完全収束とは判定していない。",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    subprocess.run(
        [
            "xelatex",
            "-interaction=nonstopmode",
            "-output-directory",
            str(report_dir),
            str(tex_path),
        ],
        check=False,
    )
    subprocess.run(
        [
            "xelatex",
            "-interaction=nonstopmode",
            "-output-directory",
            str(report_dir),
            str(tex_path),
        ],
        check=False,
    )
    print(str(pdf_path))


if __name__ == "__main__":
    main()
