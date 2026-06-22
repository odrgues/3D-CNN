"""
Testes do extrator de características R(2+1)D-18.

Testes que NÃO precisam de GPU:
  - feature_dim é 512 (valor esperado da arquitetura)

Testes que precisam de PyTorch (skipped localmente se ausente):
  - modelo carrega sem erros
  - extract() retorna (B, feature_dim) float32
  - sem NaN ou inf na saída
  - release() não gera exceção

Execução:
    pytest tests/test_feature_extractor.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch
    from src.models.feature_extractor import FeatureExtractor
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch não instalado")
class TestFeatureExtractorRGB:
    """Testes do extrator RGB em CPU (sem GPU necessária)."""

    def test_loads_without_error(self):
        extractor = FeatureExtractor(modality="rgb", device="cpu", use_amp=False)
        assert extractor is not None
        extractor.release()

    def test_feature_dim_is_512(self):
        extractor = FeatureExtractor(modality="rgb", device="cpu", use_amp=False)
        assert extractor.feature_dim == 512, (
            f"feature_dim esperado=512, obtido={extractor.feature_dim}"
        )
        extractor.release()

    def test_extract_output_shape(self):
        extractor = FeatureExtractor(modality="rgb", device="cpu", use_amp=False)
        B, C, T, H, W = 2, 3, 16, 112, 112
        clips = torch.randn(B, C, T, H, W)
        features = extractor.extract(clips)
        assert features.shape == (B, extractor.feature_dim), (
            f"Esperado ({B}, {extractor.feature_dim}), obtido {features.shape}"
        )
        extractor.release()

    def test_extract_output_dtype(self):
        extractor = FeatureExtractor(modality="rgb", device="cpu", use_amp=False)
        clips = torch.randn(1, 3, 16, 112, 112)
        features = extractor.extract(clips)
        assert features.dtype == torch.float32
        extractor.release()

    def test_no_nan_or_inf(self):
        extractor = FeatureExtractor(modality="rgb", device="cpu", use_amp=False)
        clips = torch.randn(2, 3, 16, 112, 112)
        features = extractor.extract(clips)
        assert not torch.any(torch.isnan(features)), "NaN detectado na saída"
        assert not torch.any(torch.isinf(features)), "inf detectado na saída"
        extractor.release()

    def test_backbone_is_frozen(self):
        extractor = FeatureExtractor(modality="rgb", device="cpu", use_amp=False)
        # Nenhum parâmetro deve ter requires_grad=True
        trainable = [p for p in extractor._model.parameters() if p.requires_grad]
        assert len(trainable) == 0, f"{len(trainable)} parâmetros não congelados"
        extractor.release()

    def test_release_does_not_raise(self):
        extractor = FeatureExtractor(modality="rgb", device="cpu", use_amp=False)
        extractor.release()  # não deve lançar exceção


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch não instalado")
class TestFeatureExtractorIR:
    """Testes do extrator NIR (mesma arquitetura, modalidade diferente)."""

    def test_feature_dim_matches_rgb(self):
        rgb_ext = FeatureExtractor(modality="rgb", device="cpu", use_amp=False)
        ir_ext = FeatureExtractor(modality="ir", device="cpu", use_amp=False)
        assert rgb_ext.feature_dim == ir_ext.feature_dim, (
            "feature_dim deve ser igual para RGB e IR (mesma arquitetura)"
        )
        rgb_ext.release()
        ir_ext.release()

    def test_extract_shape_same_as_rgb(self):
        extractor = FeatureExtractor(modality="ir", device="cpu", use_amp=False)
        clips = torch.randn(3, 3, 16, 112, 112)
        features = extractor.extract(clips)
        assert features.shape == (3, 512)
        extractor.release()
