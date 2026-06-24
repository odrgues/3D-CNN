"""
Comparação dos três modelos (RGB, NIR, Fusão) após avaliação individual.

Saídas:
    outputs/comparison/model_comparison.csv
    outputs/comparison/model_comparison.png
    outputs/comparison/per_class_comparison.csv
    outputs/comparison/per_class_f1_comparison.png
    outputs/comparison/experiment_summary.md
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.evaluation.plots import plot_model_comparison, plot_per_class_f1
from src.utils import ensure_dir, get_logger

logger = get_logger("comparison")


def compare_models(
    results: dict[str, dict],
    class_names: list[str],
    output_dir: str | Path,
) -> dict:
    """
    Gera tabela comparativa e gráficos a partir dos resultados de avaliação.

    Args:
        results:     {modality: metrics_dict} — saída de run_evaluation().
        class_names: Lista de nomes das classes.
        output_dir:  Diretório de saída (outputs/comparison/).

    Returns:
        Dicionário com o resumo comparativo.
    """
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    # ── Tabela de métricas globais ─────────────────────────────────────────
    rows = []
    for modality in ["rgb", "ir", "fusion"]:
        if modality not in results:
            continue
        m = results[modality]
        rows.append({
            "modality":           modality,
            "accuracy":           round(m.get("accuracy", 0), 4),
            "precision_macro":    round(m.get("precision_macro", 0), 4),
            "recall_macro":       round(m.get("recall_macro", 0), 4),
            "f1_macro":           round(m.get("f1_macro", 0), 4),
            "precision_weighted": round(m.get("precision_weighted", 0), 4),
            "recall_weighted":    round(m.get("recall_weighted", 0), 4),
            "f1_weighted":        round(m.get("f1_weighted", 0), 4),
            "num_test_samples":   m.get("num_test_samples", 0),
        })

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(output_dir / "model_comparison.csv", index=False)
    logger.info(f"model_comparison.csv salvo.")

    plot_model_comparison(comparison_df, output_dir / "model_comparison.png")
    logger.info("model_comparison.png salvo.")

    # ── Tabela de F1 por classe ────────────────────────────────────────────
    per_class_rows = []
    for cls in class_names:
        row: dict = {"class_name": cls}
        for modality in ["rgb", "ir", "fusion"]:
            if modality not in results:
                continue
            pc = results[modality].get("per_class", {}).get(cls, {})
            row[f"{modality}_f1"]       = round(pc.get("f1", 0), 4)
            row[f"{modality}_precision"] = round(pc.get("precision", 0), 4)
            row[f"{modality}_recall"]    = round(pc.get("recall", 0), 4)
            row[f"{modality}_support"]   = pc.get("support", 0)
        per_class_rows.append(row)

    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(output_dir / "per_class_comparison.csv", index=False)
    logger.info("per_class_comparison.csv salvo.")

    plot_per_class_f1(per_class_df, output_dir / "per_class_f1_comparison.png")
    logger.info("per_class_f1_comparison.png salvo.")

    # ── Resumo textual ────────────────────────────────────────────────────
    summary = _build_summary(results, comparison_df, per_class_df, class_names)
    (output_dir / "experiment_summary.md").write_text(summary, encoding="utf-8")
    logger.info("experiment_summary.md salvo.")

    return {
        "comparison_csv":   str(output_dir / "model_comparison.csv"),
        "per_class_csv":    str(output_dir / "per_class_comparison.csv"),
        "summary_md":       str(output_dir / "experiment_summary.md"),
    }


def _build_summary(
    results: dict,
    comparison_df: pd.DataFrame,
    per_class_df: pd.DataFrame,
    class_names: list[str],
) -> str:
    lines = ["# Resumo Comparativo dos Experimentos\n"]

    # Tabela global
    lines.append("## Métricas Globais (conjunto de teste)\n")
    lines.append("| Modalidade | Acurácia | Precisão (M) | Revocação (M) | F1 Macro | F1 Weighted |")
    lines.append("|---|---|---|---|---|---|")
    for _, row in comparison_df.iterrows():
        lines.append(
            f"| {row['modality'].upper()} "
            f"| {row['accuracy']:.4f} "
            f"| {row['precision_macro']:.4f} "
            f"| {row['recall_macro']:.4f} "
            f"| {row['f1_macro']:.4f} "
            f"| {row['f1_weighted']:.4f} |"
        )
    lines.append("")

    # Tabela por classe (F1)
    lines.append("## F1-score por Classe\n")
    header = "| Classe | RGB | NIR | Fusão | Melhor |"
    sep    = "|---|---|---|---|---|"
    lines.append(header)
    lines.append(sep)
    for _, row in per_class_df.iterrows():
        vals = {
            "RGB":   row.get("rgb_f1", 0),
            "NIR":   row.get("ir_f1", 0),
            "Fusão": row.get("fusion_f1", 0),
        }
        best = max(vals, key=vals.get)
        lines.append(
            f"| {row['class_name']} "
            f"| {vals['RGB']:.4f} "
            f"| {vals['NIR']:.4f} "
            f"| {vals['Fusão']:.4f} "
            f"| **{best}** |"
        )
    lines.append("")

    # Perguntas de pesquisa
    lines.append("## Respostas às Perguntas de Pesquisa\n")

    rgb_f1     = results.get("rgb",    {}).get("f1_macro", 0)
    ir_f1      = results.get("ir",     {}).get("f1_macro", 0)
    fusion_f1  = results.get("fusion", {}).get("f1_macro", 0)

    lines.append(f"- **Fusão supera RGB?** {'Sim' if fusion_f1 > rgb_f1 else 'Não'} "
                 f"({fusion_f1:.4f} vs {rgb_f1:.4f}, Δ={fusion_f1 - rgb_f1:+.4f})")
    lines.append(f"- **Fusão supera NIR?** {'Sim' if fusion_f1 > ir_f1 else 'Não'} "
                 f"({fusion_f1:.4f} vs {ir_f1:.4f}, Δ={fusion_f1 - ir_f1:+.4f})")
    lines.append(f"- **RGB supera NIR?**   {'Sim' if rgb_f1 > ir_f1 else 'Não'} "
                 f"({rgb_f1:.4f} vs {ir_f1:.4f}, Δ={rgb_f1 - ir_f1:+.4f})")
    lines.append("")

    # Classes onde NIR ajudou
    nir_helps = [
        r["class_name"] for _, r in per_class_df.iterrows()
        if r.get("ir_f1", 0) > r.get("rgb_f1", 0)
    ]
    fusion_helps = [
        r["class_name"] for _, r in per_class_df.iterrows()
        if r.get("fusion_f1", 0) > max(r.get("rgb_f1", 0), r.get("ir_f1", 0))
    ]
    lines.append(f"- **Classes onde NIR supera RGB:** {nir_helps if nir_helps else 'nenhuma'}")
    lines.append(f"- **Classes onde fusão supera ambos:** {fusion_helps if fusion_helps else 'nenhuma'}")
    lines.append("")
    lines.append("*Análise detalhada de erros: ver `error_analysis.md`.*\n")

    return "\n".join(lines)
