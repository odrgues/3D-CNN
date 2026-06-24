"""
Avaliação de um classificador treinado sobre o conjunto de teste.

Saídas por modalidade:
    outputs/{modality}/test_metrics.json
    outputs/{modality}/classification_report.txt
    outputs/{modality}/classification_report.csv
    outputs/{modality}/confusion_matrix.png
    outputs/{modality}/predictions.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.features.feature_storage import load_features_from_index
from src.models.classifiers import ModalityClassifier
from src.training.metrics import (
    compute_metrics,
    get_classification_report,
    get_confusion_matrix,
)
from src.utils import ensure_dir, get_logger, save_json

logger = get_logger("evaluate")


def run_evaluation(
    checkpoint_path: str | Path,
    test_index: str | Path,
    output_dir: str | Path,
    device: str = "cpu",
) -> dict:
    """
    Avalia um classificador treinado no conjunto de teste.

    Args:
        checkpoint_path: Caminho para best_classifier.pth.
        test_index:      Índice CSV das features de teste.
        output_dir:      Diretório de saída dos artefatos.
        device:          Dispositivo para inferência.

    Returns:
        Dicionário com todas as métricas do conjunto de teste.
    """
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    # Carrega checkpoint
    logger.info(f"Carregando checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    modality   = ckpt["modality"]
    class_names = ckpt["class_names"]
    input_dim  = ckpt["input_dim"]
    num_classes = ckpt["num_classes"]

    logger.info(f"Modalidade: {modality} | input_dim: {input_dim} | classes: {class_names}")

    # Reconstrói o modelo
    model = ModalityClassifier(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dim=ckpt.get("config", {}).get("hidden_dim", 256),
        dropout=0.0,       # sem dropout na inferência
        use_l2_norm=True,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    # Carrega features de teste
    logger.info(f"Carregando features de teste: {test_index}")
    features, labels, sample_ids = load_features_from_index(test_index)
    features = features.float().to(device)
    labels_np = labels.numpy()

    # Inferência
    logger.info("Executando inferência...")
    all_preds: list[int] = []
    all_probs: list[float] = []

    batch_size = 256
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = features[start : start + batch_size]
            logits = model(batch)
            probs  = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
            all_preds.extend(pred.cpu().tolist())
            all_probs.extend(conf.cpu().tolist())

    preds_np = np.array(all_preds)

    # Métricas globais e por classe
    metrics = compute_metrics(labels_np, preds_np, class_names)
    metrics["modality"] = modality
    metrics["num_test_samples"] = len(labels_np)
    metrics["checkpoint"] = str(checkpoint_path)

    logger.info(
        f"accuracy={metrics['accuracy']:.4f} | "
        f"f1_macro={metrics['f1_macro']:.4f} | "
        f"f1_weighted={metrics['f1_weighted']:.4f}"
    )

    # Salva métricas JSON
    save_json(metrics, output_dir / "test_metrics.json")

    # Relatório de classificação (texto)
    report_txt = get_classification_report(labels_np, preds_np, class_names)
    (output_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    logger.info(f"\n{report_txt}")

    # Relatório de classificação (CSV)
    rows = []
    for cls in class_names:
        pc = metrics["per_class"].get(cls, {})
        rows.append({
            "class_name": cls,
            "precision":  pc.get("precision", 0.0),
            "recall":     pc.get("recall", 0.0),
            "f1":         pc.get("f1", 0.0),
            "support":    pc.get("support", 0),
        })
    pd.DataFrame(rows).to_csv(output_dir / "classification_report.csv", index=False)

    # Matriz de confusão
    cm = get_confusion_matrix(labels_np, preds_np)
    from src.evaluation.plots import plot_confusion_matrix
    plot_confusion_matrix(
        cm=cm,
        class_names=class_names,
        title=f"Matriz de Confusão — {modality.upper()}",
        output_path=output_dir / "confusion_matrix.png",
    )

    # Predictions CSV
    id_to_class = {i: name for i, name in enumerate(class_names)}
    pred_rows = []
    for i, sid in enumerate(sample_ids):
        pred_rows.append({
            "sample_id":       sid,
            "true_label":      int(labels_np[i]),
            "true_class":      id_to_class.get(int(labels_np[i]), "unknown"),
            "predicted_label": int(preds_np[i]),
            "predicted_class": id_to_class.get(int(preds_np[i]), "unknown"),
            "confidence":      round(float(all_probs[i]), 4),
            "correct":         int(labels_np[i]) == int(preds_np[i]),
        })
    pd.DataFrame(pred_rows).to_csv(output_dir / "predictions.csv", index=False)

    logger.info(f"Artefatos salvos em: {output_dir}")
    return metrics
