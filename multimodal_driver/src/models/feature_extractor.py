"""
Extrator de características espaço-temporais com R(2+1)D-18 congelada.

A rede é carregada com pesos Kinetics-400 via API oficial, a camada fc
final é substituída por Identity, e todos os parâmetros são congelados.
Fine-tuning parcial é tratado como experimento futuro e opcional.

Uso:
    extractor = FeatureExtractor(modality='rgb', device='cuda')
    features = extractor.extract(clips)   # (B, 512)
    extractor.release()
"""
from __future__ import annotations

import gc

import torch
import torch.nn as nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18


class FeatureExtractor:
    """
    Extrator baseado na R(2+1)D-18 pré-treinada no Kinetics-400.

    Args:
        modality:  'rgb' ou 'ir' — usado apenas para logging.
        device:    'cuda', 'mps' ou 'cpu'.
        use_amp:   Precisão mista automática (ativa somente com CUDA).
    """

    def __init__(
        self,
        modality: str,
        device: str = "cpu",
        use_amp: bool = True,
    ) -> None:
        self.modality = modality
        self.device = device
        self.use_amp = use_amp and device == "cuda"

        weights = R2Plus1D_18_Weights.DEFAULT
        model = r2plus1d_18(weights=weights)

        # Dimensão do vetor obtida da arquitetura, não fixada manualmente
        self._feature_dim: int = model.fc.in_features

        # Substitui o classificador por identidade → rede vira extratora
        model.fc = nn.Identity()

        # Congela todos os parâmetros
        for param in model.parameters():
            param.requires_grad = False

        self._model = model.to(device).eval()

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def extract(self, clips: torch.Tensor) -> torch.Tensor:
        """
        Extrai vetores de características de um batch de clipes.

        Args:
            clips: Tensor (B, C, T, H, W) float32.

        Returns:
            Tensor (B, feature_dim) float32 na CPU.
        """
        clips = clips.to(self.device, non_blocking=True)

        with torch.inference_mode():
            if self.use_amp:
                with torch.autocast(device_type="cuda"):
                    features = self._model(clips)
            else:
                features = self._model(clips)

        return features.cpu().float()

    def release(self) -> None:
        """Remove o modelo da memória e limpa o cache da GPU."""
        del self._model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
