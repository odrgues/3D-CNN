"""
Early stopping baseado em uma métrica de validação.

Uso:
    stopper = EarlyStopping(patience=5, mode='max')
    for epoch in range(epochs):
        val_f1 = ...
        if stopper(val_f1):
            break
    best = stopper.best_value
"""
from __future__ import annotations


class EarlyStopping:
    """
    Para o treinamento quando a métrica de validação para de melhorar.

    Args:
        patience:  Épocas sem melhora antes de parar.
        min_delta: Mínimo de melhora considerado significativo.
        mode:      'max' para métricas como F1; 'min' para loss.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "max",
    ) -> None:
        if mode not in ("max", "min"):
            raise ValueError(f"mode deve ser 'max' ou 'min', recebido: {mode!r}")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self._best: float = float("-inf") if mode == "max" else float("inf")
        self._counter: int = 0
        self._improved: bool = False

    def __call__(self, metric: float) -> bool:
        """
        Atualiza o estado e retorna True se o treinamento deve parar.

        Args:
            metric: Valor da métrica nesta época.

        Returns:
            True se o critério de parada for atingido.
        """
        if self.mode == "max":
            improved = metric > self._best + self.min_delta
        else:
            improved = metric < self._best - self.min_delta

        if improved:
            self._best = metric
            self._counter = 0
            self._improved = True
        else:
            self._counter += 1
            self._improved = False

        return self._counter >= self.patience

    @property
    def best_value(self) -> float:
        return self._best

    @property
    def improved(self) -> bool:
        """True se a última chamada resultou em melhora."""
        return self._improved

    @property
    def counter(self) -> int:
        """Épocas consecutivas sem melhora."""
        return self._counter
