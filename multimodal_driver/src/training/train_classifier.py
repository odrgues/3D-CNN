"""
Loop de treinamento dos classificadores RGB, NIR e fusão.

Fluxo:
    1. Carrega features de treino e validação dos índices CSV.
    2. Cria DataLoader em memória (features já extraídas).
    3. Treina com AdamW + scheduler cosseno + early stopping.
    4. Salva o melhor checkpoint por val_f1_macro.
    5. Gera training_log.csv e training_curves.png.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.features.feature_storage import load_features_from_index
from src.models.classifiers import build_classifier
from src.training.early_stopping import EarlyStopping
from src.training.losses import get_criterion
from src.training.metrics import compute_metrics
from src.utils import ensure_dir, get_logger, save_json

logger = get_logger("train_classifier")


# ── Dataset em memória ────────────────────────────────────────────────────

def _load_split(index_csv: str | Path) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Carrega features e rótulos de um índice CSV."""
    features, labels, sample_ids = load_features_from_index(index_csv)
    return features.float(), labels.long(), sample_ids


def _make_dataloader(
    features: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    dataset = TensorDataset(features, labels)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )


# ── Epoch helpers ─────────────────────────────────────────────────────────

def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: str,
    class_names: list[str],
    train: bool,
) -> dict:
    model.train(train)
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.set_grad_enabled(train):
        for features, labels in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(features)
            loss = criterion(logits, labels)

            if train and optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().tolist())

    n = len(all_labels)
    metrics = compute_metrics(all_labels, all_preds, class_names)
    metrics["loss"] = total_loss / n if n > 0 else 0.0
    return metrics


# ── Checkpoint ───────────────────────────────────────────────────────────

def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    val_f1_macro: float,
    modality: str,
    cfg,
    class_names: list[str],
) -> None:
    # feature_dim = dimensão por modalidade (512); input_dim pode ser 1024 para fusão
    per_modality_dim = model.input_dim // 2 if modality == "fusion" else model.input_dim
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "epoch": epoch,
            "val_f1_macro": val_f1_macro,
            "modality": modality,
            "num_classes": model.num_classes,
            "feature_dim": per_modality_dim,
            "input_dim": model.input_dim,
            "class_names": class_names,
            "class_map": {name: i for i, name in enumerate(class_names)},
            "seed": getattr(cfg, "seed", 42),
            "config": {
                "num_classes": getattr(cfg, "num_classes", 6),
                "classifier_learning_rate": getattr(cfg, "classifier_learning_rate", 1e-3),
                "weight_decay": getattr(cfg, "weight_decay", 1e-4),
                "epochs": getattr(cfg, "epochs", 30),
                "early_stopping_patience": getattr(cfg, "early_stopping_patience", 5),
            },
        },
        path,
    )


# ── Gráficos ─────────────────────────────────────────────────────────────

def _plot_curves(log: list[dict], out_path: Path) -> None:
    epochs = [r["epoch"] for r in log]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, [r["train_loss"] for r in log], label="train")
    axes[0].plot(epochs, [r["val_loss"] for r in log], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Época")
    axes[0].legend()

    axes[1].plot(epochs, [r["train_f1_macro"] for r in log], label="train")
    axes[1].plot(epochs, [r["val_f1_macro"] for r in log], label="val")
    axes[1].set_title("F1 Macro")
    axes[1].set_xlabel("Época")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=100)
    plt.close(fig)


# ── Função principal ──────────────────────────────────────────────────────

def train_classifier(
    cfg,
    modality: str,
    train_index: str | Path,
    val_index: str | Path,
    output_dir: str | Path,
    resume_checkpoint: str | Path | None = None,
) -> dict:
    """
    Treina um classificador para a modalidade indicada.

    Args:
        cfg:               Configuração do projeto.
        modality:          'rgb', 'ir' ou 'fusion'.
        train_index:       Índice CSV das features de treino.
        val_index:         Índice CSV das features de validação.
        output_dir:        Diretório de saída dos artefatos.
        resume_checkpoint: Checkpoint para retomada (opcional).

    Returns:
        Dicionário com métricas finais do melhor epoch.
    """
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    device = getattr(cfg, "_device", "cpu")
    batch_size = getattr(cfg, "classifier_batch_size", 64)
    lr = getattr(cfg, "classifier_learning_rate", 1e-3)
    weight_decay = getattr(cfg, "weight_decay", 1e-4)
    epochs = getattr(cfg, "epochs", 30)
    patience = getattr(cfg, "early_stopping_patience", 5)
    num_classes = getattr(cfg, "num_classes", 6)
    num_workers = 0  # features já estão em memória

    class_map = getattr(cfg, "class_map", None)
    class_names = list(class_map.to_dict().keys()) if class_map else [str(i) for i in range(num_classes)]

    logger.info(f"=== Treinamento [{modality.upper()}] ===")
    logger.info(f"Device: {device} | epochs: {epochs} | lr: {lr} | batch: {batch_size}")

    # Carrega features
    logger.info("Carregando features de treino...")
    train_feat, train_lbl, _ = _load_split(train_index)
    logger.info("Carregando features de validação...")
    val_feat, val_lbl, _ = _load_split(val_index)

    feature_dim = train_feat.shape[1]
    logger.info(f"feature_dim={feature_dim} | treino={len(train_lbl)} | val={len(val_lbl)}")

    # DataLoaders
    train_loader = _make_dataloader(train_feat, train_lbl, batch_size, shuffle=True, num_workers=num_workers)
    val_loader = _make_dataloader(val_feat, val_lbl, batch_size, shuffle=False, num_workers=num_workers)

    # Modelo
    model = build_classifier(
        modality=modality,
        feature_dim=feature_dim if modality != "fusion" else feature_dim // 2,
        num_classes=num_classes,
        hidden_dim=getattr(cfg, "classifier_hidden_dim", 256),
        dropout=getattr(cfg, "classifier_dropout", 0.3),
        use_l2_norm=True,
    ).to(device)

    # Loss com pesos de classe (calculados só no treino)
    criterion = get_criterion(
        labels=train_lbl.tolist(),
        num_classes=num_classes,
        device=device,
        use_class_weights=True,
    )

    # Otimizador e scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Early stopping
    stopper = EarlyStopping(patience=patience, mode="max")

    # Retomada de checkpoint
    start_epoch = 0
    if resume_checkpoint and Path(resume_checkpoint).exists():
        ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") and scheduler:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        logger.info(f"Retomando do epoch {start_epoch} (val_f1={ckpt.get('val_f1_macro', 0):.4f})")

    best_path = output_dir / "best_classifier.pth"
    last_path = output_dir / "last_checkpoint.pth"
    log_path = output_dir / "training_log.csv"
    curves_path = output_dir / "training_curves.png"

    log_rows: list[dict] = []
    best_val_f1 = 0.0

    for epoch in range(start_epoch, epochs):
        t0 = time.time()

        train_metrics = _run_epoch(model, train_loader, criterion, optimizer, device, class_names, train=True)
        val_metrics = _run_epoch(model, val_loader, criterion, None, device, class_names, train=False)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        val_f1 = val_metrics["f1_macro"]
        row = {
            "epoch": epoch + 1,
            "train_loss": round(train_metrics["loss"], 5),
            "train_accuracy": round(train_metrics["accuracy"], 4),
            "train_f1_macro": round(train_metrics["f1_macro"], 4),
            "val_loss": round(val_metrics["loss"], 5),
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_precision_macro": round(val_metrics["precision_macro"], 4),
            "val_recall_macro": round(val_metrics["recall_macro"], 4),
            "val_f1_macro": round(val_f1, 4),
            "learning_rate": round(current_lr, 8),
            "elapsed_s": round(time.time() - t0, 1),
        }
        log_rows.append(row)

        logger.info(
            f"Epoch {epoch+1}/{epochs} | "
            f"train_loss={row['train_loss']} train_f1={row['train_f1_macro']} | "
            f"val_loss={row['val_loss']} val_f1={row['val_f1_macro']} | "
            f"lr={current_lr:.6f}"
        )

        # Salva melhor checkpoint
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            _save_checkpoint(best_path, model, optimizer, scheduler, epoch + 1, val_f1, modality, cfg, class_names)
            logger.info(f"  → Melhor checkpoint salvo (val_f1={val_f1:.4f})")

        # Salva último checkpoint (para retomada)
        _save_checkpoint(last_path, model, optimizer, scheduler, epoch + 1, val_f1, modality, cfg, class_names)

        # Early stopping
        if stopper(val_f1):
            logger.info(f"Early stopping ativado na época {epoch+1}.")
            break

    # Salva log CSV
    if log_rows:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
            writer.writeheader()
            writer.writerows(log_rows)
        logger.info(f"Log salvo: {log_path}")
        _plot_curves(log_rows, curves_path)
        logger.info(f"Curvas salvas: {curves_path}")

    logger.info(f"Melhor val_f1_macro = {best_val_f1:.4f}")

    result = {
        "modality": modality,
        "best_val_f1_macro": best_val_f1,
        "total_epochs": len(log_rows),
        "best_checkpoint": str(best_path),
    }
    save_json(result, output_dir / "train_result.json")
    return result
