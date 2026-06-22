"""
Armazenamento de vetores de características em shards .pt e rastreamento de progresso.

Estrutura de cada shard:
    {
        'sample_ids':  list[str],
        'features':    torch.Tensor (N, feature_dim),
        'labels':      torch.Tensor (N,) int64,
        'class_names': list[str],
        'subject_ids': list[str],
    }

Índice gerado (feature_index_{modality}_{split}.csv):
    sample_id, modality, split, shard_path, position_in_shard, label, class_name

Manifesto de progresso ({modality}_{split}_manifest.csv):
    sample_id, status, processed_at, error_message
    status: 'completed' | 'failed'
"""
from __future__ import annotations

import logging
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

logger = logging.getLogger(__name__)


class ShardWriter:
    """Acumula vetores e os persiste em shards ao atingir o tamanho configurado."""

    def __init__(
        self,
        output_dir: Path,
        modality: str,
        split: str,
        shard_size: int = 500,
        backup_dir: Path | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.modality = modality
        self.split = split
        self.shard_size = shard_size
        self.backup_dir = Path(backup_dir) if backup_dir else None
        if self.backup_dir:
            self.backup_dir.mkdir(parents=True, exist_ok=True)

        self._buf_ids: list[str] = []
        self._buf_features: list[torch.Tensor] = []
        self._buf_labels: list[int] = []
        self._buf_classes: list[str] = []
        self._buf_subjects: list[str] = []

        # Retomada: começa após shards já existentes para não sobrescrever
        existing_shards = sorted(self.output_dir.glob(f"{modality}_{split}_shard_*.pt"))
        self._shard_n = len(existing_shards)

        # Pré-carrega índice existente para que finalize() inclua shards restaurados
        self._index_rows: list[dict] = []
        existing_idx = self.output_dir / f"feature_index_{modality}_{split}.csv"
        if existing_idx.exists():
            for _, row in pd.read_csv(existing_idx).iterrows():
                self._index_rows.append(row.to_dict())

    def add(
        self,
        sample_id: str,
        feature: torch.Tensor,
        label: int,
        class_name: str,
        subject_id: str,
    ) -> None:
        self._buf_ids.append(sample_id)
        self._buf_features.append(feature.cpu().float())
        self._buf_labels.append(int(label))
        self._buf_classes.append(str(class_name))
        self._buf_subjects.append(str(subject_id))
        if len(self._buf_ids) >= self.shard_size:
            self._flush()

    def _flush(self) -> None:
        if not self._buf_ids:
            return
        name = f"{self.modality}_{self.split}_shard_{self._shard_n:03d}.pt"
        path = self.output_dir / name
        features = torch.stack(self._buf_features)

        if torch.any(torch.isnan(features)):
            logger.warning(f"NaN detectado em {name}")
        if torch.any(torch.isinf(features)):
            logger.warning(f"inf detectado em {name}")

        torch.save(
            {
                "sample_ids": list(self._buf_ids),
                "features": features,
                "labels": torch.tensor(self._buf_labels, dtype=torch.long),
                "class_names": list(self._buf_classes),
                "subject_ids": list(self._buf_subjects),
            },
            path,
        )
        logger.info(f"Shard salvo: {path.name} | {len(self._buf_ids)} amostras | dim={features.shape[1]}")

        # Copia para backup (Drive) imediatamente após salvar
        if self.backup_dir:
            try:
                shutil.copy2(path, self.backup_dir / path.name)
                logger.info(f"Shard copiado para backup: {self.backup_dir / path.name}")
            except Exception as exc:
                logger.warning(f"Falha ao copiar shard para backup: {exc}")

        for pos, sid in enumerate(self._buf_ids):
            self._index_rows.append(
                {
                    "sample_id": sid,
                    "modality": self.modality,
                    "split": self.split,
                    "shard_path": str(path),
                    "position_in_shard": pos,
                    "label": self._buf_labels[pos],
                    "class_name": self._buf_classes[pos],
                }
            )

        self._shard_n += 1
        self._buf_ids.clear()
        self._buf_features.clear()
        self._buf_labels.clear()
        self._buf_classes.clear()
        self._buf_subjects.clear()

    def finalize(self) -> str:
        """Salva o último shard (buffer restante) e o arquivo de índice."""
        self._flush()
        idx_path = self.output_dir / f"feature_index_{self.modality}_{self.split}.csv"
        if self._index_rows:
            pd.DataFrame(self._index_rows).to_csv(idx_path, index=False)
            logger.info(f"Índice salvo: {idx_path.name} ({len(self._index_rows)} amostras)")
        return str(idx_path)


class ManifestTracker:
    """Rastreia progresso da extração para permitir retomada após interrupção."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._rows: dict[str, dict] = {}
        if self.path.exists():
            for _, row in pd.read_csv(self.path).iterrows():
                self._rows[str(row["sample_id"])] = row.to_dict()

    def is_completed(self, sample_id: str) -> bool:
        return self._rows.get(str(sample_id), {}).get("status") == "completed"

    def mark_completed(self, sample_id: str) -> None:
        self._rows[str(sample_id)] = {
            "sample_id": sample_id,
            "status": "completed",
            "processed_at": datetime.now().isoformat(),
            "error_message": "",
        }

    def mark_failed(self, sample_id: str, error: str = "") -> None:
        self._rows[str(sample_id)] = {
            "sample_id": sample_id,
            "status": "failed",
            "processed_at": datetime.now().isoformat(),
            "error_message": str(error)[:300],
        }

    def save(self, backup_dir: Path | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(list(self._rows.values())).to_csv(self.path, index=False)
        # Copia manifesto para backup (Drive) se informado
        if backup_dir:
            try:
                backup_dir = Path(backup_dir)
                backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.path, backup_dir / self.path.name)
            except Exception as exc:
                logger.warning(f"Falha ao copiar manifesto para backup: {exc}")

    def summary(self) -> dict:
        statuses = [r["status"] for r in self._rows.values()]
        return {
            "total": len(statuses),
            "completed": statuses.count("completed"),
            "failed": statuses.count("failed"),
        }


def load_features_from_index(
    index_csv: str | Path,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """
    Carrega todos os shards listados em um índice CSV.

    Returns:
        (features, labels, sample_ids)
    """
    df = pd.read_csv(index_csv)
    shard_paths = df["shard_path"].unique().tolist()

    all_features, all_labels, all_ids = [], [], []
    for p in shard_paths:
        data = torch.load(p, weights_only=True)
        all_features.append(data["features"])
        all_labels.append(data["labels"])
        all_ids.extend(data["sample_ids"])

    return torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0), all_ids
