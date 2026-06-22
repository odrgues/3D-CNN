"""
Pipeline de extração de características RGB com R(2+1)D-18.

Fluxo:
    CSV de metadados → load_clip → RGBTransform → FeatureExtractor → ShardWriter
    Manifesto rastreia progresso → retomada automática após interrupção.
"""
from __future__ import annotations

import gc
import logging
import time
from pathlib import Path

import pandas as pd
import torch

from src.data.transforms import get_rgb_transform
from src.data.video_reader import load_clip
from src.features.feature_storage import ManifestTracker, ShardWriter
from src.models.feature_extractor import FeatureExtractor
from src.utils import ensure_dir, get_logger, remap_video_path

logger = get_logger("extract_rgb")


def run_rgb_extraction(
    cfg,
    splits: list[str] | None = None,
    overwrite: bool = False,
    drive_backup_dir: str | None = None,
) -> dict[str, str]:
    """
    Extrai e armazena vetores de características RGB para os splits indicados.

    Args:
        cfg:      Configuração do projeto.
        splits:   Lista de splits a processar. None → todos (train, val, test).
        overwrite: Se True, reprocessa amostras já concluídas.

    Returns:
        Dict {split: caminho do índice CSV gerado}.
    """
    if splits is None:
        splits = ["train", "val", "test"]

    local_root = Path(getattr(cfg, "local_root", "."))
    metadata_dir = local_root / "data" / "processed" / "metadata"
    feature_dir = local_root / "data" / "processed" / "features" / "rgb"
    progress_dir = local_root / "outputs" / "progress"

    ensure_dir(feature_dir)
    ensure_dir(progress_dir)

    device = getattr(cfg, "_device", "cpu")
    use_amp = getattr(cfg, "use_amp", False)
    batch_size = getattr(cfg, "feature_extraction_batch_size", 2)
    num_frames = getattr(cfg, "num_frames", 16)
    shard_size = getattr(cfg, "feature_shard_size", 500)
    data_root = getattr(cfg, "data_root", "")

    rgb_transform = get_rgb_transform(cfg)

    logger.info("Carregando R(2+1)D-18 RGB...")
    extractor = FeatureExtractor(modality="rgb", device=device, use_amp=use_amp)
    logger.info(f"feature_dim = {extractor.feature_dim} | device = {device}")

    index_paths: dict[str, str] = {}

    for split in splits:
        csv_path = metadata_dir / f"{split}.csv"
        if not csv_path.exists():
            logger.warning(f"CSV não encontrado, pulando: {csv_path}")
            continue

        drive_feat_backup = Path(drive_backup_dir) / "data" / "processed" / "features" / "rgb" if drive_backup_dir else None
        drive_prog_backup = Path(drive_backup_dir) / "outputs" / "progress" if drive_backup_dir else None

        df = pd.read_csv(csv_path)
        manifest = ManifestTracker(progress_dir / f"rgb_{split}_manifest.csv")

        writer = ShardWriter(
            feature_dir, modality="rgb", split=split,
            shard_size=shard_size, backup_dir=drive_feat_backup,
        )

        n_total = len(df)
        n_already = sum(1 for sid in df["sample_id"] if manifest.is_completed(sid))
        n_todo = n_total - n_already if not overwrite else n_total
        logger.info(f"[{split}] {n_total} amostras | {n_already} já concluídas | {n_todo} a processar")

        batch_tensors: list[torch.Tensor] = []
        batch_rows: list[dict] = []
        n_done = 0
        n_logged = 0
        log_interval = max(50, batch_size)  # loga pelo menos a cada batch_size amostras
        t0 = time.time()

        for _, row in df.iterrows():
            sid = str(row["sample_id"])

            if not overwrite and manifest.is_completed(sid):
                continue

            try:
                video_path = remap_video_path(str(row["rgb_path"]), data_root)
                clip = load_clip(
                    video_path,
                    int(row["rgb_frame_start"]),
                    int(row["rgb_frame_end"]),
                    num_frames=num_frames,
                    as_rgb=True,
                )
                tensor = rgb_transform(clip)
            except Exception as exc:
                logger.warning(f"Erro ao carregar {sid}: {exc}")
                manifest.mark_failed(sid, str(exc))
                continue

            batch_tensors.append(tensor)
            batch_rows.append(row.to_dict())

            if len(batch_tensors) >= batch_size:
                n_done += _flush_batch(batch_tensors, batch_rows, extractor, writer, manifest)
                batch_tensors.clear()
                batch_rows.clear()

                if n_done - n_logged >= log_interval:
                    n_logged = n_done
                    manifest.save(backup_dir=drive_prog_backup)
                    elapsed = time.time() - t0
                    rate = n_done / elapsed if elapsed > 0 else 0
                    logger.info(f"  [{split}] {n_done}/{n_todo} | {rate:.1f} amostras/s")

        # Processa o restante do último batch
        if batch_tensors:
            n_done += _flush_batch(batch_tensors, batch_rows, extractor, writer, manifest)

        manifest.save(backup_dir=drive_prog_backup)
        index_path = writer.finalize()
        index_paths[split] = index_path

        summary = manifest.summary()
        elapsed = time.time() - t0
        logger.info(
            f"[{split}] concluído: {summary['completed']} OK | "
            f"{summary['failed']} falhas | {elapsed:.1f}s"
        )

    extractor.release()
    logger.info("R(2+1)D-18 RGB liberada da memória.")
    return index_paths


def _flush_batch(
    tensors: list[torch.Tensor],
    rows: list[dict],
    extractor: FeatureExtractor,
    writer: ShardWriter,
    manifest: ManifestTracker,
) -> int:
    """Extrai features de um batch e as armazena. Retorna quantidade processada."""
    clips = torch.stack(tensors)
    try:
        features = extractor.extract(clips)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            logger.error("CUDA OOM — reduza feature_extraction_batch_size.")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return 0
        raise

    for i, row in enumerate(rows):
        if i >= features.shape[0]:
            break
        writer.add(
            sample_id=str(row["sample_id"]),
            feature=features[i],
            label=int(row["label"]),
            class_name=str(row["class_name"]),
            subject_id=str(row["subject_id"]),
        )
        manifest.mark_completed(str(row["sample_id"]))

    return len(rows)
