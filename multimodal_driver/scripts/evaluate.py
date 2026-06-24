"""
Script de avaliação dos classificadores RGB, NIR e Fusão.

Uso:
    # Avaliar um modelo específico
    python scripts/evaluate.py --mode rgb
    python scripts/evaluate.py --mode ir
    python scripts/evaluate.py --mode fusion

    # Avaliar os três e gerar comparação
    python scripts/evaluate.py --mode all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import detect_device, load_config
from src.evaluation.comparison import compare_models
from src.evaluation.error_analysis import run_error_analysis
from src.evaluation.evaluate import run_evaluation
from src.utils import get_logger, load_json

import pandas as pd

logger = get_logger("evaluate_script")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Avalia classificadores RGB, NIR e Fusão.")
    p.add_argument("--mode", choices=["rgb", "ir", "fusion", "all"], default="all")
    p.add_argument("--env", default=None)
    p.add_argument("--local-root", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cfg = load_config(env=args.env)
    if args.local_root:
        cfg.local_root = args.local_root

    cfg._device = detect_device(cfg)
    device = cfg._device

    local_root   = Path(cfg.local_root)
    feature_base = local_root / "data" / "processed" / "features"
    model_base   = local_root / "models"
    output_base  = local_root / "outputs"

    class_names = list(cfg.class_map.to_dict().keys())

    modalities = ["rgb", "ir", "fusion"] if args.mode == "all" else [args.mode]
    results: dict[str, dict] = {}

    for modality in modalities:
        checkpoint = model_base / modality / "best_classifier.pth"
        test_index = feature_base / modality / f"feature_index_{modality}_test.csv"
        out_dir    = output_base / modality

        if not checkpoint.exists():
            logger.warning(f"Checkpoint não encontrado: {checkpoint} — pulando {modality}.")
            continue
        if not test_index.exists():
            logger.warning(f"Índice de teste não encontrado: {test_index} — pulando {modality}.")
            continue

        logger.info(f"\n{'='*50}\nAvaliando {modality.upper()}\n{'='*50}")
        metrics = run_evaluation(
            checkpoint_path=checkpoint,
            test_index=test_index,
            output_dir=out_dir,
            device=device,
        )
        results[modality] = metrics

    # Comparação e análise de erros (apenas quando houver mais de um modelo)
    if len(results) >= 2:
        logger.info("\nGerando comparação entre modelos...")
        compare_models(results, class_names, output_base / "comparison")

        # Carrega predictions para análise de erros
        predictions: dict[str, pd.DataFrame | None] = {}
        for modality in ["rgb", "ir", "fusion"]:
            pred_path = output_base / modality / "predictions.csv"
            predictions[modality] = pd.read_csv(pred_path) if pred_path.exists() else None

        logger.info("Gerando análise de erros...")
        run_error_analysis(predictions, output_base / "comparison")

    logger.info("\nAvaliação concluída.")
    for modality, m in results.items():
        logger.info(
            f"  {modality.upper()}: accuracy={m['accuracy']:.4f} | "
            f"f1_macro={m['f1_macro']:.4f} | f1_weighted={m['f1_weighted']:.4f}"
        )


if __name__ == "__main__":
    main()
