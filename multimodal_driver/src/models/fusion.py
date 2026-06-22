"""
Construção das características de fusão a partir de vetores RGB e NIR armazenados.

A estratégia de fusão é concatenação intermediária:
    vetor RGB (512) + vetor NIR (512) → vetor fusão (1024)

O classificador de fusão usa ModalityClassifier com input_dim=1024,
idêntico em estrutura aos classificadores individuais.

Este módulo fornece a função que combina os índices RGB e NIR por sample_id.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import torch

from src.features.feature_storage import ShardWriter, load_features_from_index
from src.utils import ensure_dir, get_logger

logger = get_logger("fusion")


def build_fusion_features(
    rgb_index_csv: str | Path,
    ir_index_csv: str | Path,
    output_dir: str | Path,
    split: str,
    overwrite: bool = False,
) -> str:
    """
    Combina vetores RGB e NIR por sample_id e salva shards de fusão.

    Apenas amostras presentes nos dois índices são incluídas.
    Amostras sem par em alguma modalidade são descartadas e registradas.

    Args:
        rgb_index_csv: Índice das features RGB do split.
        ir_index_csv:  Índice das features NIR do split.
        output_dir:    Diretório onde os shards de fusão serão salvos.
        split:         Nome do split ('train', 'val', 'test').
        overwrite:     Se True, reconstrói mesmo que o índice já exista.

    Returns:
        Caminho do índice CSV de fusão gerado.
    """
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    fusion_index_path = output_dir / f"feature_index_fusion_{split}.csv"
    if fusion_index_path.exists() and not overwrite:
        logger.info(f"Índice de fusão já existe, pulando: {fusion_index_path.name}")
        return str(fusion_index_path)

    logger.info(f"[{split}] Construindo features de fusão...")

    # Carrega features RGB
    rgb_features, rgb_labels, rgb_ids = load_features_from_index(rgb_index_csv)
    rgb_map = {sid: i for i, sid in enumerate(rgb_ids)}

    # Carrega features NIR
    ir_features, ir_labels, ir_ids = load_features_from_index(ir_index_csv)
    ir_map = {sid: i for i, sid in enumerate(ir_ids)}

    # Encontra sample_ids comuns
    common_ids = sorted(set(rgb_ids) & set(ir_ids))
    only_rgb = len(set(rgb_ids) - set(ir_ids))
    only_ir = len(set(ir_ids) - set(rgb_ids))

    logger.info(
        f"[{split}] RGB={len(rgb_ids)} | NIR={len(ir_ids)} | "
        f"pareados={len(common_ids)} | só_RGB={only_rgb} | só_NIR={only_ir}"
    )

    if not common_ids:
        raise ValueError(f"Nenhum sample_id comum entre RGB e NIR para split={split!r}")

    # Constrói tensores de fusão
    writer = ShardWriter(output_dir, modality="fusion", split=split, shard_size=500)

    # Lê rótulos do CSV RGB para recuperar class_name e subject_id
    rgb_df = pd.read_csv(rgb_index_csv)
    rgb_meta = rgb_df.set_index("sample_id")[["label", "class_name"]].to_dict("index")

    for sid in common_ids:
        rgb_vec = rgb_features[rgb_map[sid]]
        ir_vec = ir_features[ir_map[sid]]
        fused = torch.cat([rgb_vec, ir_vec], dim=0)   # (1024,)

        meta = rgb_meta.get(sid, {})
        writer.add(
            sample_id=sid,
            feature=fused,
            label=int(meta.get("label", rgb_labels[rgb_map[sid]].item())),
            class_name=str(meta.get("class_name", "")),
            subject_id=sid.split("_")[0] if "_" in sid else "",
        )

    index_path = writer.finalize()
    logger.info(f"[{split}] Fusão concluída: {len(common_ids)} amostras → {index_path}")
    return index_path
