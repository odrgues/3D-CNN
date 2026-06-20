"""
Transformações de pré-processamento para clipes de vídeo RGB e NIR.

Regras:
  - rgb_transform e ir_transform são SEMPRE separadas
  - Não aplicar ColorJitter ao NIR
  - Não aplicar flip horizontal (posição do volante tem significado espacial)
  - Normalização com estatísticas Kinetics-400 para ambas as modalidades (v1)

Normalização documentada:
  Estatísticas: Kinetics-400
  mean = [0.43216, 0.394666, 0.37645]
  std  = [0.22803, 0.22145,  0.216989]
  Intervalo de entrada: [0, 1] (uint8 dividido por 255)
  Aplicada: após redimensionamento, antes de retornar o tensor

Formato de entrada:  numpy (T, H, W, C), dtype uint8
Formato de saída:    torch.Tensor (C, T, H, W), dtype float32
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as TF


# Estatísticas Kinetics-400 (usadas para pré-treinamento da R(2+1)D-18)
KINETICS_MEAN = [0.43216, 0.394666, 0.37645]
KINETICS_STD = [0.22803, 0.22145, 0.216989]


def _numpy_to_tensor(frames: np.ndarray) -> torch.Tensor:
    """
    Converte (T, H, W, C) uint8 → (C, T, H, W) float32 em [0, 1].
    """
    # (T, H, W, C) → tensor float32
    tensor = torch.from_numpy(frames.copy()).float() / 255.0
    # (T, H, W, C) → (T, C, H, W) → (C, T, H, W)
    return tensor.permute(0, 3, 1, 2).permute(1, 0, 2, 3)


def _resize_clip(tensor: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """
    Redimensiona um clipe (C, T, H, W) para (C, T, height, width).
    Processa como batch (T, C, H, W) para usar F.interpolate eficientemente.
    """
    C, T, H, W = tensor.shape
    # (C, T, H, W) → (T, C, H, W) para interpolate
    frames = tensor.permute(1, 0, 2, 3)
    frames = TF.interpolate(
        frames, size=(height, width), mode="bilinear", align_corners=False
    )
    return frames.permute(1, 0, 2, 3)  # (C, T, H, W)


def _normalize_clip(
    tensor: torch.Tensor,
    mean: list[float],
    std: list[float],
) -> torch.Tensor:
    """
    Normaliza (C, T, H, W) canal a canal.
    """
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1, 1)
    return (tensor - mean_t) / std_t


class RGBTransform:
    """
    Transforma um clipe RGB de numpy (T, H, W, 3) para tensor (3, T, H, W).

    Etapas:
      1. numpy → tensor float [0, 1]
      2. Redimensiona para (frame_height, frame_width)
      3. Normaliza com estatísticas Kinetics-400
    """

    def __init__(
        self,
        frame_height: int = 112,
        frame_width: int = 112,
        mean: list[float] = KINETICS_MEAN,
        std: list[float] = KINETICS_STD,
    ) -> None:
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.mean = mean
        self.std = std

    def __call__(self, frames: np.ndarray) -> torch.Tensor:
        tensor = _numpy_to_tensor(frames)
        tensor = _resize_clip(tensor, self.frame_height, self.frame_width)
        tensor = _normalize_clip(tensor, self.mean, self.std)
        return tensor  # (3, T, H, W)


class NIRTransform:
    """
    Transforma um clipe NIR de numpy (T, H, W, 3) para tensor (3, T, H, W).

    O NIR do Drive&Act já está armazenado em 3 canais. Não aplicamos
    ColorJitter nem flip horizontal, apenas redimensionamento e normalização.

    Usamos as mesmas estatísticas Kinetics-400 na v1. Decisão documentada:
    os valores de pixel NIR têm distribuição diferente do RGB, mas o uso
    das mesmas estatísticas simplifica o pipeline inicial. Estatísticas
    específicas para NIR poderão ser calculadas como experimento futuro.
    """

    def __init__(
        self,
        frame_height: int = 112,
        frame_width: int = 112,
        mean: list[float] = KINETICS_MEAN,
        std: list[float] = KINETICS_STD,
    ) -> None:
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.mean = mean
        self.std = std

    def __call__(self, frames: np.ndarray) -> torch.Tensor:
        tensor = _numpy_to_tensor(frames)
        tensor = _resize_clip(tensor, self.frame_height, self.frame_width)
        tensor = _normalize_clip(tensor, self.mean, self.std)
        return tensor  # (3, T, H, W)


def get_rgb_transform(cfg=None) -> Callable:
    """Retorna a transformação RGB configurada."""
    h = getattr(cfg, "frame_height", 112) if cfg else 112
    w = getattr(cfg, "frame_width", 112) if cfg else 112
    return RGBTransform(frame_height=h, frame_width=w)


def get_nir_transform(cfg=None) -> Callable:
    """Retorna a transformação NIR configurada."""
    h = getattr(cfg, "frame_height", 112) if cfg else 112
    w = getattr(cfg, "frame_width", 112) if cfg else 112
    return NIRTransform(frame_height=h, frame_width=w)
