"""
Análise de erros de classificação a partir das predições dos três modelos.

Saídas:
    outputs/comparison/error_analysis.csv
    outputs/comparison/error_analysis.md
    outputs/comparison/fusion_gain_cases.csv
    outputs/comparison/fusion_failure_cases.csv
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import ensure_dir, get_logger

logger = get_logger("error_analysis")


def run_error_analysis(
    predictions: dict[str, pd.DataFrame],
    output_dir: str | Path,
) -> None:
    """
    Analisa os erros de classificação comparando os três modelos.

    Args:
        predictions: {'rgb': df, 'ir': df, 'fusion': df}
                     Cada df deve ter colunas:
                     sample_id, true_class, predicted_class, confidence, correct
        output_dir:  Diretório de saída (outputs/comparison/).
    """
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    available = {k: v for k, v in predictions.items() if v is not None}
    if len(available) < 2:
        logger.warning("Menos de dois modelos disponíveis — análise de erros limitada.")

    # ── 1. Erros com alta confiança ───────────────────────────────────────
    error_rows = []
    for modality, df in available.items():
        wrong = df[~df["correct"]].copy()
        wrong["modality"] = modality
        wrong["error_type"] = wrong.apply(
            lambda r: f"{r['true_class']} → {r['predicted_class']}", axis=1
        )
        error_rows.append(wrong)

    if error_rows:
        all_errors = pd.concat(error_rows, ignore_index=True)
        all_errors.sort_values("confidence", ascending=False, inplace=True)
        all_errors.to_csv(output_dir / "error_analysis.csv", index=False)
        logger.info(f"error_analysis.csv: {len(all_errors)} erros registrados.")

    # ── 2. Pares mais confundidos por modalidade ──────────────────────────
    confusion_pairs: dict[str, pd.Series] = {}
    for modality, df in available.items():
        wrong = df[~df["correct"]]
        pair_counts = wrong.groupby(["true_class", "predicted_class"]).size().sort_values(ascending=False)
        confusion_pairs[modality] = pair_counts

    # ── 3. Casos de ganho da fusão ────────────────────────────────────────
    if "rgb" in available and "ir" in available and "fusion" in available:
        rgb_df    = available["rgb"].set_index("sample_id")
        ir_df     = available["ir"].set_index("sample_id")
        fusion_df = available["fusion"].set_index("sample_id")

        common_ids = rgb_df.index.intersection(ir_df.index).intersection(fusion_df.index)
        logger.info(f"Amostras comuns nos três modelos: {len(common_ids)}")

        gain_rows    = []
        failure_rows = []

        for sid in common_ids:
            rgb_ok    = bool(rgb_df.loc[sid, "correct"])
            ir_ok     = bool(ir_df.loc[sid, "correct"])
            fusion_ok = bool(fusion_df.loc[sid, "correct"])
            true_cls  = str(rgb_df.loc[sid, "true_class"])

            base = {
                "sample_id":       sid,
                "true_class":      true_cls,
                "rgb_pred":        str(rgb_df.loc[sid, "predicted_class"]),
                "ir_pred":         str(ir_df.loc[sid, "predicted_class"]),
                "fusion_pred":     str(fusion_df.loc[sid, "predicted_class"]),
                "rgb_correct":     rgb_ok,
                "ir_correct":      ir_ok,
                "fusion_correct":  fusion_ok,
                "rgb_conf":        round(float(rgb_df.loc[sid, "confidence"]), 4),
                "ir_conf":         round(float(ir_df.loc[sid, "confidence"]), 4),
                "fusion_conf":     round(float(fusion_df.loc[sid, "confidence"]), 4),
            }

            # Fusão corrigiu erro de pelo menos um modelo individual
            if fusion_ok and (not rgb_ok or not ir_ok):
                gain_rows.append(base)

            # Fusão errou mas pelo menos um modelo individual acertou
            if not fusion_ok and (rgb_ok or ir_ok):
                failure_rows.append(base)

        gain_df = pd.DataFrame(gain_rows)
        fail_df = pd.DataFrame(failure_rows)

        gain_df.to_csv(output_dir / "fusion_gain_cases.csv", index=False)
        fail_df.to_csv(output_dir / "fusion_failure_cases.csv", index=False)
        logger.info(f"Casos de ganho da fusão: {len(gain_df)}")
        logger.info(f"Casos de falha da fusão: {len(fail_df)}")
    else:
        gain_df = pd.DataFrame()
        fail_df = pd.DataFrame()
        confusion_pairs = {}

    # ── 4. Relatório textual ──────────────────────────────────────────────
    report = _build_report(available, confusion_pairs, gain_df, fail_df)
    (output_dir / "error_analysis.md").write_text(report, encoding="utf-8")
    logger.info("error_analysis.md salvo.")


def _build_report(
    available: dict[str, pd.DataFrame],
    confusion_pairs: dict[str, pd.Series],
    gain_df: pd.DataFrame,
    fail_df: pd.DataFrame,
) -> str:
    lines = ["# Análise de Erros\n"]
    lines.append("> Formulações causais são hipóteses que precisam ser confirmadas "
                 "pela inspeção visual dos vídeos.\n")

    # Pares mais confundidos
    lines.append("## Pares de Classes Mais Confundidas\n")
    for modality, pairs in confusion_pairs.items():
        lines.append(f"### {modality.upper()}\n")
        if pairs.empty:
            lines.append("Nenhum erro registrado.\n")
            continue
        lines.append("| Real → Previsto | Ocorrências |")
        lines.append("|---|---|")
        for (true_cls, pred_cls), count in pairs.head(10).items():
            lines.append(f"| {true_cls} → {pred_cls} | {count} |")
        lines.append("")

    # Classes com menor F1
    lines.append("## Observações por Modalidade\n")
    for modality, df in available.items():
        total  = len(df)
        errors = (~df["correct"]).sum()
        rate   = errors / total if total > 0 else 0
        lines.append(f"- **{modality.upper()}:** {errors}/{total} erros ({rate:.1%})")

        # Classe com pior recall
        wrong_by_class = df[~df["correct"]].groupby("true_class").size().sort_values(ascending=False)
        if not wrong_by_class.empty:
            worst = wrong_by_class.index[0]
            lines.append(f"  - Classe com mais erros: **{worst}** ({wrong_by_class.iloc[0]} erros)")
    lines.append("")

    # Ganhos da fusão
    if not gain_df.empty:
        lines.append(f"## Casos de Ganho da Fusão ({len(gain_df)} amostras)\n")
        lines.append("A fusão classificou corretamente amostras em que pelo menos um modelo "
                     "individual errou. Os resultados sugerem que as duas modalidades fornecem "
                     "informação complementar nesses casos.\n")
        gain_by_class = gain_df.groupby("true_class").size().sort_values(ascending=False)
        lines.append("| Classe | Ganhos |")
        lines.append("|---|---|")
        for cls, cnt in gain_by_class.items():
            lines.append(f"| {cls} | {cnt} |")
        lines.append("")

    # Falhas da fusão
    if not fail_df.empty:
        lines.append(f"## Casos de Falha da Fusão ({len(fail_df)} amostras)\n")
        lines.append("A fusão errou amostras que pelo menos um modelo individual classificou "
                     "corretamente. Uma possível explicação é que o vetor NIR introduziu "
                     "informação conflitante nesses casos específicos. "
                     "Essa hipótese precisa ser confirmada pela inspeção dos vídeos.\n")
        fail_by_class = fail_df.groupby("true_class").size().sort_values(ascending=False)
        lines.append("| Classe | Falhas |")
        lines.append("|---|---|")
        for cls, cnt in fail_by_class.items():
            lines.append(f"| {cls} | {cnt} |")
        lines.append("")

    return "\n".join(lines)
