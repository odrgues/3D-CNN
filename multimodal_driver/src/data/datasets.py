"""
Dataset PyTorch para carregamento de clipes de vídeo RGB, NIR e fusão.

Modos:
    'rgb'    → retorna (rgb_tensor, label)
    'ir'     → retorna (ir_tensor, label)
    'fusion' → retorna (rgb_tensor, ir_tensor, label)

Cada tensor tem forma: (3, T, H, W) = (3, 16, 112, 112)
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.video_reader import load_clip
from src.data.transforms import get_rgb_transform, get_nir_transform

Mode = Literal["rgb", "ir", "fusion"]


class VideoClipDataset(Dataset):
    """
    Carrega clipes de vídeo a partir de um CSV de metadados.

    Args:
        metadata_csv:   Caminho para train.csv, val.csv ou test.csv.
        mode:           'rgb', 'ir' ou 'fusion'.
        num_frames:     Número de frames por clipe (default: 16).
        rgb_transform:  Transformação para o clipe RGB.
        ir_transform:   Transformação para o clipe NIR.
        cfg:            Objeto de configuração (opcional — usa defaults se None).
    """

    def __init__(
        self,
        metadata_csv: str | Path,
        mode: Mode = "fusion",
        num_frames: int = 16,
        rgb_transform: Callable | None = None,
        ir_transform: Callable | None = None,
        cfg=None,
    ) -> None:
        self.df = pd.read_csv(metadata_csv)
        self.mode = mode
        self.num_frames = num_frames
        self.rgb_transform = rgb_transform or get_rgb_transform(cfg)
        self.ir_transform = ir_transform or get_nir_transform(cfg)

        # No modo fusion, garante que só há amostras pareadas
        if mode == "fusion":
            before = len(self.df)
            self.df = self.df[self.df["pair_status"] == "paired"].reset_index(drop=True)
            if len(self.df) < before:
                import warnings
                warnings.warn(
                    f"Modo fusion: {before - len(self.df)} amostras não pareadas removidas."
                )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        label = int(row["label"])

        if self.mode == "rgb":
            clip = load_clip(
                row["rgb_path"],
                int(row["rgb_frame_start"]),
                int(row["rgb_frame_end"]),
                num_frames=self.num_frames,
                as_rgb=True,
            )
            return self.rgb_transform(clip), label

        if self.mode == "ir":
            clip = load_clip(
                row["ir_path"],
                int(row["ir_frame_start"]),
                int(row["ir_frame_end"]),
                num_frames=self.num_frames,
                as_rgb=False,  # NIR não precisa de conversão BGR→RGB
            )
            return self.ir_transform(clip), label

        # mode == "fusion"
        rgb_clip = load_clip(
            row["rgb_path"],
            int(row["rgb_frame_start"]),
            int(row["rgb_frame_end"]),
            num_frames=self.num_frames,
            as_rgb=True,
        )
        ir_clip = load_clip(
            row["ir_path"],
            int(row["ir_frame_start"]),
            int(row["ir_frame_end"]),
            num_frames=self.num_frames,
            as_rgb=False,
        )
        return self.rgb_transform(rgb_clip), self.ir_transform(ir_clip), label

    def get_class_weights(self) -> torch.Tensor:
        """
        Calcula pesos inversamente proporcionais à frequência de cada classe.
        Deve ser chamado APENAS sobre o conjunto de treino.
        """
        counts = self.df["label"].value_counts().sort_index()
        num_classes = counts.index.max() + 1
        weights = torch.zeros(num_classes)
        total = len(self.df)
        for label, count in counts.items():
            weights[int(label)] = total / (num_classes * count)
        return weights
