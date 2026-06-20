"""
Gera os arquivos de metadados do projeto.

Uso:
    python scripts/build_metadata.py --env local
    python scripts/build_metadata.py --env colab

Saídas:
    data/processed/metadata/all_samples.csv
    data/processed/metadata/paired_samples.csv
    data/processed/metadata/train.csv
    data/processed/metadata/val.csv
    data/processed/metadata/test.csv
    outputs/data_analysis/modality_pairing_report.csv
    outputs/data_analysis/missing_modality_report.csv
    outputs/data_analysis/pairing_summary.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Garante que o pacote src é encontrado independente de onde o script é chamado
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.config import load_config
from src.data.annotations import load_all_splits
from src.data.pairing import pair_modalities
from src.utils import ensure_dir, get_logger, save_json, timestamp_id


def main(env: str) -> None:
    logger = get_logger("build_metadata")
    logger.info(f"Iniciando geração de metadados | ambiente={env}")

    # ── Configuração ──────────────────────────────────────────────────────────
    cfg = load_config(env=env)
    split_index = int(getattr(cfg, "annotation_split", "split_0").split("_")[-1])

    # Resolve caminhos
    data_root = Path(cfg.data_root)
    annotations_dir = data_root / cfg.annotations_dir
    project_root = Path(getattr(cfg, "local_root", str(PROJECT_ROOT)))

    metadata_dir = project_root / "data" / "processed" / "metadata"
    analysis_dir = project_root / "outputs" / "data_analysis"
    ensure_dir(metadata_dir)
    ensure_dir(analysis_dir)

    logger.info(f"data_root:        {data_root}")
    logger.info(f"annotations_dir:  {annotations_dir}")
    logger.info(f"split_index:      {split_index}")

    # ── Leitura das anotações ─────────────────────────────────────────────────
    logger.info("Lendo anotações RGB...")
    rgb_df = load_all_splits(
        annotations_dir,
        camera=cfg.camera_rgb,
        split_index=split_index,
    )
    logger.info(f"  RGB: {len(rgb_df)} segmentos")

    logger.info("Lendo anotações NIR...")
    nir_df = load_all_splits(
        annotations_dir,
        camera=cfg.camera_ir,
        split_index=split_index,
    )
    logger.info(f"  NIR: {len(nir_df)} segmentos")

    # ── Mapeamento de classes ─────────────────────────────────────────────────
    original_to_final = cfg.original_to_final.to_dict()
    class_map = cfg.class_map.to_dict()

    logger.info(f"Classes selecionadas: {list(class_map.keys())}")

    # ── Pareamento ────────────────────────────────────────────────────────────
    logger.info("Pareando modalidades RGB e NIR...")
    all_samples = pair_modalities(
        rgb_df=rgb_df,
        nir_df=nir_df,
        original_to_final=original_to_final,
        class_map=class_map,
        data_root=data_root,
        camera_rgb=cfg.camera_rgb,
        camera_ir=cfg.camera_ir,
    )
    logger.info(f"  Total de amostras (classes selecionadas): {len(all_samples)}")

    # ── Validações ────────────────────────────────────────────────────────────
    _validate(all_samples, logger)

    # ── Salva all_samples.csv ─────────────────────────────────────────────────
    all_samples.to_csv(metadata_dir / "all_samples.csv", index=False)
    logger.info(f"Salvo: {metadata_dir / 'all_samples.csv'}")

    # ── paired_samples.csv — apenas amostras com os dois vídeos válidos ───────
    paired = all_samples[all_samples["pair_status"] == "paired"].copy()
    paired.to_csv(metadata_dir / "paired_samples.csv", index=False)
    logger.info(f"Salvo: {metadata_dir / 'paired_samples.csv'} ({len(paired)} amostras)")

    # ── Divisões individuais ──────────────────────────────────────────────────
    for split in ("train", "val", "test"):
        split_df = paired[paired["split"] == split]
        split_df.to_csv(metadata_dir / f"{split}.csv", index=False)
        logger.info(f"Salvo: {metadata_dir / f'{split}.csv'} ({len(split_df)} amostras)")

    # ── Relatório de pareamento ───────────────────────────────────────────────
    pairing_report = (
        all_samples.groupby(["class_name", "pair_status"])
        .size()
        .reset_index(name="count")
    )
    pairing_report.to_csv(analysis_dir / "modality_pairing_report.csv", index=False)

    missing = all_samples[all_samples["pair_status"] != "paired"][
        ["sample_id", "rgb_path", "ir_path", "class_name", "split", "pair_status"]
    ]
    missing.to_csv(analysis_dir / "missing_modality_report.csv", index=False)

    # ── Resumo JSON ───────────────────────────────────────────────────────────
    summary = _build_summary(all_samples, paired, cfg)
    save_json(summary, analysis_dir / "pairing_summary.json")

    # ── Imprime resumo ────────────────────────────────────────────────────────
    logger.info("")
    logger.info("=== RESUMO ===")
    logger.info(f"  Total de amostras selecionadas: {len(all_samples)}")
    logger.info(f"  Amostras pareadas:              {len(paired)}")
    logger.info(f"  Amostras com problema:          {len(missing)}")
    logger.info("")
    logger.info("  Distribuição por classe (pareadas):")
    dist = paired.groupby(["class_name", "split"]).size().unstack(fill_value=0)
    for cls in class_map:
        if cls in dist.index:
            row = dist.loc[cls]
            logger.info(
                f"    {cls}: "
                f"train={row.get('train', 0)} "
                f"val={row.get('val', 0)} "
                f"test={row.get('test', 0)} "
                f"total={row.sum()}"
            )
    logger.info("")
    logger.info("Metadados gerados com sucesso.")


def _validate(df: pd.DataFrame, logger) -> None:
    """Verificações básicas de integridade."""
    # IDs duplicados
    dups = df["sample_id"].duplicated().sum()
    if dups:
        logger.warning(f"ATENÇÃO: {dups} sample_ids duplicados encontrados!")
    else:
        logger.info("  Validação: sem sample_ids duplicados.")

    # Labels válidos
    valid_labels = set(range(6))
    invalid = df[~df["label"].isin(valid_labels)]
    if len(invalid):
        logger.warning(f"ATENÇÃO: {len(invalid)} amostras com label inválido!")
    else:
        logger.info("  Validação: todos os labels são válidos (0-5).")

    # Sem sobreposição de participantes entre divisões (na parte pareada)
    paired_df = df[df["pair_status"] == "paired"]
    train_subj = set(paired_df[paired_df["split"] == "train"]["subject_id"])
    val_subj = set(paired_df[paired_df["split"] == "val"]["subject_id"])
    test_subj = set(paired_df[paired_df["split"] == "test"]["subject_id"])

    overlap_tv = train_subj & val_subj
    overlap_tt = train_subj & test_subj
    overlap_vt = val_subj & test_subj

    if overlap_tv or overlap_tt or overlap_vt:
        logger.warning(f"ATENÇÃO: sobreposição de participantes: {overlap_tv | overlap_tt | overlap_vt}")
    else:
        logger.info("  Validação: sem sobreposição de participantes entre divisões.")


def _build_summary(all_df: pd.DataFrame, paired_df: pd.DataFrame, cfg) -> dict:
    class_map = cfg.class_map.to_dict()
    per_class = {}
    for cls, idx in class_map.items():
        cls_paired = paired_df[paired_df["class_name"] == cls]
        per_class[cls] = {
            "class_id": idx,
            "total_paired": len(cls_paired),
            "train": int((cls_paired["split"] == "train").sum()),
            "val": int((cls_paired["split"] == "val").sum()),
            "test": int((cls_paired["split"] == "test").sum()),
        }

    return {
        "generated_at": timestamp_id(),
        "annotation_split": cfg.annotation_split,
        "camera_rgb": cfg.camera_rgb,
        "camera_ir": cfg.camera_ir,
        "total_selected_samples": len(all_df),
        "total_paired_samples": len(paired_df),
        "total_missing": int((all_df["pair_status"] != "paired").sum()),
        "pair_status_counts": all_df["pair_status"].value_counts().to_dict(),
        "per_class": per_class,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera metadados do projeto.")
    parser.add_argument(
        "--env",
        default="local",
        choices=["local", "colab"],
        help="Ambiente de execução (default: local)",
    )
    args = parser.parse_args()
    main(args.env)
