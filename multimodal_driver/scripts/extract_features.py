"""
Script de extração de características RGB ou NIR com R(2+1)D-18.

Uso:
    python scripts/extract_features.py --mode rgb
    python scripts/extract_features.py --mode ir
    python scripts/extract_features.py --mode rgb --splits train val --overwrite
    python scripts/extract_features.py --mode ir --local-root /content/multimodal_driver

O script salva vetores em shards .pt e mantém um manifesto de progresso.
Execute novamente para retomar de onde parou após uma interrupção.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import detect_device, load_config
from src.seed import set_seed
from src.utils import get_logger, log_environment

logger = get_logger("extract_features")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extrai características com R(2+1)D-18.")
    p.add_argument("--mode", choices=["rgb", "ir"], required=True,
                   help="Modalidade a extrair.")
    p.add_argument("--splits", nargs="+", default=None,
                   choices=["train", "val", "test"],
                   help="Splits a processar (padrão: todos).")
    p.add_argument("--overwrite", action="store_true",
                   help="Reprocessa amostras já concluídas.")
    p.add_argument("--env", default=None,
                   help="Ambiente de configuração (colab, local).")
    p.add_argument("--local-root", default=None,
                   help="Sobrescreve local_root do config (útil no Colab).")
    p.add_argument("--data-root", default=None,
                   help="Sobrescreve data_root do config.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cfg = load_config(env=args.env)

    # Sobrescreve caminhos se fornecidos via argumento
    if args.local_root:
        cfg.local_root = args.local_root
    if args.data_root:
        cfg.data_root = args.data_root

    set_seed(cfg.seed)
    device = detect_device(cfg)
    cfg._device = device

    env_info = log_environment()
    logger.info(f"Python {env_info['python_version']} | PyTorch {env_info['torch_version']}")
    logger.info(f"Modo: {args.mode} | Device: {device} | Splits: {args.splits or 'todos'}")
    logger.info(f"local_root: {cfg.local_root}")

    if args.mode == "rgb":
        from src.features.extract_rgb import run_rgb_extraction
        index_paths = run_rgb_extraction(cfg, splits=args.splits, overwrite=args.overwrite)
    else:
        from src.features.extract_ir import run_ir_extraction
        index_paths = run_ir_extraction(cfg, splits=args.splits, overwrite=args.overwrite)

    logger.info("Extração concluída.")
    for split, path in index_paths.items():
        logger.info(f"  {split}: {path}")


if __name__ == "__main__":
    main()
