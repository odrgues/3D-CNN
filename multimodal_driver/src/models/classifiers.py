"""
Classificadores MLP para características espaço-temporais.

A mesma arquitetura é usada para RGB, NIR e fusão — apenas o input_dim varia:
  - RGB:    input_dim = 512
  - NIR:    input_dim = 512
  - Fusão:  input_dim = 1024 (512 RGB + 512 NIR concatenados)

Fluxo:
    features → [L2 norm] → LayerNorm → Linear → ReLU → Dropout → Linear → logits

Não aplicar softmax antes de CrossEntropyLoss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityClassifier(nn.Module):
    """
    MLP para classificação a partir de vetores de características.

    Args:
        input_dim:    Dimensão do vetor de entrada (512 para uma modalidade,
                      1024 para fusão concatenada).
        num_classes:  Número de classes de saída.
        hidden_dim:   Dimensão da camada oculta.
        dropout:      Taxa de dropout.
        use_l2_norm:  Se True, normaliza L2 o vetor antes de entrar na rede.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        use_l2_norm: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.use_l2_norm = use_l2_norm

        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor (batch_size, input_dim).

        Returns:
            Logits (batch_size, num_classes) — sem softmax.
        """
        if self.use_l2_norm:
            x = F.normalize(x, p=2, dim=1)
        return self.net(x)


def build_classifier(
    modality: str,
    feature_dim: int,
    num_classes: int,
    hidden_dim: int = 256,
    dropout: float = 0.3,
    use_l2_norm: bool = True,
) -> ModalityClassifier:
    """
    Fábrica que cria o classificador correto para cada modalidade.

    Args:
        modality:   'rgb', 'ir' ou 'fusion'.
        feature_dim: Dimensão do vetor de uma modalidade (normalmente 512).
        num_classes: Número de classes.
        hidden_dim:  Dimensão da camada oculta.
        dropout:     Taxa de dropout.
        use_l2_norm: Normalização L2 antes da rede.

    Returns:
        ModalityClassifier configurado.
    """
    if modality == "fusion":
        input_dim = feature_dim * 2   # RGB 512 + NIR 512 = 1024
    elif modality in ("rgb", "ir"):
        input_dim = feature_dim
    else:
        raise ValueError(f"modality deve ser 'rgb', 'ir' ou 'fusion'. Recebido: {modality!r}")

    return ModalityClassifier(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        dropout=dropout,
        use_l2_norm=use_l2_norm,
    )
