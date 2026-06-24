"""
Funções de visualização para avaliação dos modelos.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    title: str,
    output_path: str | Path,
) -> None:
    """Salva matriz de confusão normalizada por linha (recall por classe)."""
    output_path = Path(output_path)
    n = len(class_names)

    # Normaliza por linha para mostrar recall por classe
    cm_norm = cm.astype(float)
    row_sums = cm_norm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm = cm_norm / row_sums

    fig, ax = plt.subplots(figsize=(max(6, n * 1.4), max(5, n * 1.2)))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Classe Prevista", fontsize=10)
    ax.set_ylabel("Classe Real", fontsize=10)
    ax.set_title(title, fontsize=11, pad=12)

    thresh = 0.5
    for i in range(n):
        for j in range(n):
            color = "white" if cm_norm[i, j] > thresh else "black"
            ax.text(
                j, i,
                f"{cm_norm[i, j]:.2f}\n({cm[i, j]})",
                ha="center", va="center",
                color=color, fontsize=7,
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(
    df: pd.DataFrame,
    output_path: str | Path,
    metric: str = "f1_macro",
) -> None:
    """
    Gráfico de barras comparando as métricas principais dos três modelos.

    Args:
        df:          DataFrame com colunas [modality, accuracy, f1_macro, f1_weighted, ...].
        output_path: Caminho de saída.
        metric:      Métrica principal a destacar.
    """
    output_path = Path(output_path)
    metrics_to_plot = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]
    metrics_to_plot = [m for m in metrics_to_plot if m in df.columns]

    x = np.arange(len(metrics_to_plot))
    width = 0.25
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (_, row) in enumerate(df.iterrows()):
        values = [row[m] for m in metrics_to_plot]
        bars = ax.bar(x + i * width, values, width, label=row["modality"].upper(), color=colors[i % 3])
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=7.5,
            )

    ax.set_xticks(x + width)
    ax.set_xticklabels([m.replace("_", " ").title() for m in metrics_to_plot], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Valor", fontsize=10)
    ax.set_title("Comparação de Desempenho — RGB vs NIR vs Fusão", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(
    per_class_df: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """
    Gráfico de barras agrupadas do F1 por classe para cada modalidade.

    Args:
        per_class_df: DataFrame com colunas [class_name, rgb_f1, ir_f1, fusion_f1].
        output_path:  Caminho de saída.
    """
    output_path = Path(output_path)
    classes = per_class_df["class_name"].tolist()
    n = len(classes)
    x = np.arange(n)
    width = 0.25
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    fig, ax = plt.subplots(figsize=(max(8, n * 1.5), 5))
    for i, (col, label) in enumerate([("rgb_f1", "RGB"), ("ir_f1", "NIR"), ("fusion_f1", "Fusão")]):
        if col not in per_class_df.columns:
            continue
        values = per_class_df[col].tolist()
        bars = ax.bar(x + i * width, values, width, label=label, color=colors[i])
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=7,
            )

    ax.set_xticks(x + width)
    ax.set_xticklabels(classes, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1-score", fontsize=10)
    ax.set_title("F1 por Classe — RGB vs NIR vs Fusão", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
