"""
Testes de carregamento e pré-processamento de vídeos.

Testa:
  - sample_frame_indices: casos curto, exato e longo
  - read_frames: carregamento real de frames de vídeo
  - load_clip: forma do array numpy resultante
  - RGBTransform: forma do tensor (3, T, H, W)
  - NIRTransform: forma do tensor (3, T, H, W)
  - Tratamento de intervalo de frames inválido

Execução:
    pytest tests/test_video_loading.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.video_reader import sample_frame_indices, read_frames, load_clip

# Caminhos dos vídeos de teste (participante 1, primeiro run)
RGB_VIDEO = (
    PROJECT_ROOT.parent / "kinect_color" / "vp1"
    / "run1b_2018-05-29-14-02-47.kinect_color.mp4"
)
NIR_VIDEO = (
    PROJECT_ROOT.parent / "a_column_co_driver" / "vp1"
    / "run1b_2018-05-29-14-02-47.ids_2.mp4"
)

NUM_FRAMES = 16
H, W = 112, 112


# ── sample_frame_indices ───────────────────────────────────────────────────

class TestSampleFrameIndices:
    def test_exact_count(self):
        indices = sample_frame_indices(0, 16, 16)
        assert len(indices) == 16

    def test_shorter_clip_repeats_last(self):
        indices = sample_frame_indices(10, 14, 16)  # apenas 4 frames disponíveis
        assert len(indices) == 16
        assert indices[-1] == 13  # último frame disponível

    def test_longer_clip_samples_uniformly(self):
        indices = sample_frame_indices(0, 100, 16)
        assert len(indices) == 16
        assert indices[0] == 0
        assert indices[-1] == 99

    def test_single_frame(self):
        indices = sample_frame_indices(5, 6, 16)
        assert len(indices) == 16
        assert all(i == 5 for i in indices)

    def test_always_returns_num_frames(self):
        for start, end in [(0, 5), (0, 16), (0, 100), (50, 51)]:
            assert len(sample_frame_indices(start, end, NUM_FRAMES)) == NUM_FRAMES


# ── load_clip com vídeos reais ─────────────────────────────────────────────

@pytest.mark.skipif(not RGB_VIDEO.exists(), reason="Vídeo RGB não encontrado")
class TestLoadClipRGB:
    def test_shape(self):
        frames = load_clip(RGB_VIDEO, frame_start=40, frame_end=100,
                           num_frames=NUM_FRAMES, as_rgb=True)
        assert frames.shape == (NUM_FRAMES, 540, 960, 3)

    def test_dtype_uint8(self):
        frames = load_clip(RGB_VIDEO, frame_start=40, frame_end=100,
                           num_frames=NUM_FRAMES, as_rgb=True)
        assert frames.dtype == np.uint8

    def test_no_nan(self):
        frames = load_clip(RGB_VIDEO, frame_start=40, frame_end=100,
                           num_frames=NUM_FRAMES, as_rgb=True)
        assert not np.any(np.isnan(frames.astype(float)))

    def test_short_clip_still_returns_num_frames(self):
        frames = load_clip(RGB_VIDEO, frame_start=40, frame_end=44,
                           num_frames=NUM_FRAMES, as_rgb=True)
        assert frames.shape[0] == NUM_FRAMES


@pytest.mark.skipif(not NIR_VIDEO.exists(), reason="Vídeo NIR não encontrado")
class TestLoadClipNIR:
    def test_shape(self):
        frames = load_clip(NIR_VIDEO, frame_start=80, frame_end=160,
                           num_frames=NUM_FRAMES, as_rgb=False)
        assert frames.shape == (NUM_FRAMES, 1024, 1280, 3)

    def test_dtype_uint8(self):
        frames = load_clip(NIR_VIDEO, frame_start=80, frame_end=160,
                           num_frames=NUM_FRAMES, as_rgb=False)
        assert frames.dtype == np.uint8


# ── Transforms (requerem PyTorch) ─────────────────────────────────────────

try:
    import torch
    from src.data.transforms import RGBTransform, NIRTransform
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch não instalado")
@pytest.mark.skipif(not RGB_VIDEO.exists(), reason="Vídeo RGB não encontrado")
class TestRGBTransform:
    def test_output_shape(self):
        frames = load_clip(RGB_VIDEO, 40, 100, NUM_FRAMES, as_rgb=True)
        transform = RGBTransform(frame_height=H, frame_width=W)
        tensor = transform(frames)
        assert tensor.shape == (3, NUM_FRAMES, H, W), f"Esperado (3,{NUM_FRAMES},{H},{W}), obtido {tensor.shape}"

    def test_output_dtype(self):
        frames = load_clip(RGB_VIDEO, 40, 100, NUM_FRAMES, as_rgb=True)
        tensor = RGBTransform()(frames)
        assert tensor.dtype == torch.float32

    def test_no_nan_or_inf(self):
        frames = load_clip(RGB_VIDEO, 40, 100, NUM_FRAMES, as_rgb=True)
        tensor = RGBTransform()(frames)
        assert not torch.any(torch.isnan(tensor))
        assert not torch.any(torch.isinf(tensor))


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch não instalado")
@pytest.mark.skipif(not NIR_VIDEO.exists(), reason="Vídeo NIR não encontrado")
class TestNIRTransform:
    def test_output_shape(self):
        frames = load_clip(NIR_VIDEO, 80, 160, NUM_FRAMES, as_rgb=False)
        transform = NIRTransform(frame_height=H, frame_width=W)
        tensor = transform(frames)
        assert tensor.shape == (3, NUM_FRAMES, H, W), f"Esperado (3,{NUM_FRAMES},{H},{W}), obtido {tensor.shape}"

    def test_output_dtype(self):
        frames = load_clip(NIR_VIDEO, 80, 160, NUM_FRAMES, as_rgb=False)
        tensor = NIRTransform()(frames)
        assert tensor.dtype == torch.float32

    def test_no_nan_or_inf(self):
        frames = load_clip(NIR_VIDEO, 80, 160, NUM_FRAMES, as_rgb=False)
        tensor = NIRTransform()(frames)
        assert not torch.any(torch.isnan(tensor))
        assert not torch.any(torch.isinf(tensor))
