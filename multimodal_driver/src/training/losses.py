"""
Funções de perda para o treinamento dos classificadores.
"""
from __future__ import annotations

import torch


def get_class_weights(
    labels: list[int],
    num_classes: int,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Calcula pesos inversamente proporcionais à frequência de cada classe.
    Deve ser chamado APENAS com os rótulos do conjunto de treinamento.

    Args:
        labels:      Lista de rótulos inteiros do treino.
        num_classes: Número total de classes.
        device:      Dispositivo para o tensor resultante.

    Returns:
        Tensor de pesos com shape (num_classes,).
    """
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for lbl in labels:
        counts[int(lbl)] += 1

    # Zera divisão por zero para classes ausentes no treino
    weights = torch.where(counts > 0, 1.0 / counts, torch.zeros_like(counts))

    # Normaliza para que a soma seja igual ao número de classes
    total = weights.sum()
    if total > 0:
        weights = weights * (num_classes / total)

    return weights.to(device)


def get_criterion(
    labels: list[int] | None,
    num_classes: int,
    device: str = "cpu",
    use_class_weights: bool = True,
) -> torch.nn.CrossEntropyLoss:
    """
    Retorna CrossEntropyLoss com ou sem pesos de classe.

    Args:
        labels:            Rótulos do treino (usados para calcular pesos).
        num_classes:       Número de classes.
        device:            Dispositivo.
        use_class_weights: Se True e labels fornecido, usa pesos.

    Returns:
        Instância de CrossEntropyLoss.
    """
    if use_class_weights and labels is not None:
        weights = get_class_weights(labels, num_classes, device)
        return torch.nn.CrossEntropyLoss(weight=weights)
    return torch.nn.CrossEntropyLoss()
