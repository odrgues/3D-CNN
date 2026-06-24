"""
Script de treinamento dos classificadores RGB, NIR e fusão.

Uso:
    python scripts/train.py --mode rgb
    python scripts/train.py --mode ir
    python scripts/train.py --mode fusion
    python scripts/train.py --mode rgb --resume models/rgb/last_checkpoint.pth
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import detect_device, load_config
from src.seed import set_seed
from src.training.train_classifier import train_classifier
from src.utils import get_logger

logger = get_logger("train")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Treina classificador RGB, NIR ou fusão.")
    p.add_argument("--mode", choices=["rgb", "ir", "fusion"], required=True)
    p.add_argument("--env", default=None, help="Ambiente de configuração (colab, local).")
    p.add_argument("--local-root", default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument("--resume", default=None, help="Checkpoint para retomada.")
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Executa smoke test: 3 épocas, patience=2, saída em outputs/smoke_test/.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cfg = load_config(env=args.env)
    if args.local_root:
        cfg.local_root = args.local_root
    if args.data_root:
        cfg.data_root = args.data_root

    if args.smoke_test:
        cfg.epochs = 3
        cfg.early_stopping_patience = 2
        logger.info("SMOKE TEST ativado — 3 épocas, patience=2")

    set_seed(cfg.seed)
    cfg._device = detect_device(cfg)

    local_root = Path(cfg.local_root)
    feature_base = local_root / "data" / "processed" / "features"
    model_dir = local_root / "models" / args.mode

    if args.mode == "fusion":
        # Constrói features de fusão se ainda não existirem
        fusion_dir = feature_base / "fusion"
        train_index = fusion_dir / "feature_index_fusion_train.csv"
        val_index = fusion_dir / "feature_index_fusion_val.csv"

        if not train_index.exists() or not val_index.exists():
            logger.info("Índices de fusão não encontrados — construindo agora...")
            from src.features.build_fusion_features import run_build_fusion
            run_build_fusion(cfg, splits=["train", "val", "test"])

        train_index_path = train_index
        val_index_path = val_index
    else:
        train_index_path = feature_base / args.mode / f"feature_index_{args.mode}_train.csv"
        val_index_path = feature_base / args.mode / f"feature_index_{args.mode}_val.csv"

    for p in [train_index_path, val_index_path]:
        if not p.exists():
            logger.error(f"Índice não encontrado: {p}")
            logger.error("Execute a extração de características antes do treinamento.")
            sys.exit(1)

    # Smoke test usa diretório separado para não sobrescrever modelos reais
    if args.smoke_test:
        model_dir = local_root / "outputs" / "smoke_test" / args.mode

    result = train_classifier(
        cfg=cfg,
        modality=args.mode,
        train_index=train_index_path,
        val_index=val_index_path,
        output_dir=model_dir,
        resume_checkpoint=args.resume,
    )

    logger.info(f"Treinamento concluído: {result}")


if __name__ == "__main__":
    main()
