"""
Script de construção das features de fusão RGB+NIR.

Chama src.models.fusion.build_fusion_features para cada split.
"""
from __future__ import annotations

from pathlib import Path

from src.models.fusion import build_fusion_features
from src.utils import get_logger

logger = get_logger("build_fusion_features")


def run_build_fusion(
    cfg,
    splits: list[str] | None = None,
    overwrite: bool = False,
) -> dict[str, str]:
    """
    Constrói features de fusão para os splits indicados.

    Returns:
        Dict {split: caminho do índice CSV de fusão}.
    """
    if splits is None:
        splits = ["train", "val", "test"]

    local_root = Path(getattr(cfg, "local_root", "."))
    rgb_dir = local_root / "data" / "processed" / "features" / "rgb"
    ir_dir = local_root / "data" / "processed" / "features" / "ir"
    fusion_dir = local_root / "data" / "processed" / "features" / "fusion"

    index_paths: dict[str, str] = {}

    for split in splits:
        rgb_index = rgb_dir / f"feature_index_rgb_{split}.csv"
        ir_index = ir_dir / f"feature_index_ir_{split}.csv"

        if not rgb_index.exists():
            logger.warning(f"Índice RGB não encontrado: {rgb_index}")
            continue
        if not ir_index.exists():
            logger.warning(f"Índice NIR não encontrado: {ir_index}")
            continue

        path = build_fusion_features(
            rgb_index_csv=rgb_index,
            ir_index_csv=ir_index,
            output_dir=fusion_dir,
            split=split,
            overwrite=overwrite,
        )
        index_paths[split] = path

    return index_paths
