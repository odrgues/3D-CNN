"""
Funções utilitárias gerais do projeto.
"""
from __future__ import annotations

import json
import logging
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def log_environment(logger: logging.Logger | None = None) -> dict[str, str]:
    """Registra e retorna informações do ambiente de execução."""
    import torch

    info: dict[str, str] = {
        "timestamp": datetime.now().isoformat(),
        "python": platform.python_version(),
        "os": platform.system(),
        "pytorch": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
    }

    try:
        import torchvision
        info["torchvision"] = torchvision.__version__
    except ImportError:
        info["torchvision"] = "não instalado"

    try:
        import numpy as np
        info["numpy"] = np.__version__
    except ImportError:
        info["numpy"] = "não instalado"

    try:
        import pandas as pd
        info["pandas"] = pd.__version__
    except ImportError:
        info["pandas"] = "não instalado"

    if torch.cuda.is_available():  # noqa: SIM108
        info["gpu_name"] = torch.cuda.get_device_name(0)
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        info["gpu_memory_gb"] = f"{total_gb:.1f}"

    if logger:
        logger.info("=== Ambiente de execução ===")
        for k, v in info.items():
            logger.info(f"  {k}: {v}")

    return info


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp_id() -> str:
    """Retorna uma string de identificação baseada no horário atual."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# Pastas de dados conhecidas — usadas para localizar o caminho relativo
_DATA_FOLDER_MARKERS = (
    "kinect_color/",
    "a_column_co_driver/",
    "activities_3s/",
)


def remap_video_path(stored_path: str, data_root: str) -> str:
    """
    Converte um caminho absoluto gravado em outra máquina para o data_root atual.

    Funciona encontrando a primeira pasta de dados conhecida no caminho armazenado
    e reconstruindo o caminho a partir dela.

    Exemplo:
        stored_path = r"c:\\Users\\user\\Desktop\\3D CNN\\kinect_color\\vp1\\file.mp4"
        data_root   = "/content/drive/Computadores/Meu laptop/3D CNN"
        → "/content/drive/Computadores/Meu laptop/3D CNN/kinect_color/vp1/file.mp4"
    """
    # Caminho já funciona neste ambiente
    if Path(stored_path).exists():
        return stored_path

    # Normaliza separadores para busca
    normalized = stored_path.replace("\\", "/")

    for marker in _DATA_FOLDER_MARKERS:
        idx = normalized.find(marker)
        if idx != -1:
            relative = normalized[idx:]          # ex: "kinect_color/vp1/file.mp4"
            remapped = str(Path(data_root) / relative)
            return remapped

    # Não reconhecido — devolve original e deixa o erro aparecer no caller
    return stored_path
