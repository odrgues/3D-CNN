"""
Leitura de clipes de vídeo do Drive&Act.

Propriedades confirmadas dos vídeos reais:
    RGB (kinect_color):     960×540,  15 FPS, 3 canais (BGR via OpenCV)
    NIR (a_column_co_driver): 1280×1024, 30 FPS, 3 canais

Os índices de frame nas anotações já correspondem à câmera correta
(rgb_frame_start para RGB, ir_frame_start para NIR), portanto não é
necessário converter timestamps nesta etapa.

Amostragem temporal:
    - Mais de num_frames disponíveis → amostragem uniforme
    - Menos de num_frames disponíveis → repete o último frame
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def sample_frame_indices(start: int, end: int, num_frames: int) -> list[int]:
    """
    Gera uma lista de num_frames índices de frame no intervalo [start, end).

    - Se o intervalo for menor que num_frames: repete o último frame.
    - Se o intervalo for maior que num_frames: amostragem uniforme.
    - Nunca usa apenas os primeiros N frames.
    """
    total = end - start
    if total <= 0:
        return [max(0, start)] * num_frames

    if total <= num_frames:
        indices = list(range(start, end))
        while len(indices) < num_frames:
            indices.append(end - 1)
        return indices

    # Amostragem uniforme: num_frames pontos igualmente espaçados
    return [int(i) for i in np.linspace(start, end - 1, num_frames)]


def read_frames(
    video_path: str | Path,
    frame_indices: list[int],
    as_rgb: bool = True,
) -> np.ndarray:
    """
    Lê frames específicos de um arquivo de vídeo.

    Args:
        video_path:    Caminho para o arquivo .mp4.
        frame_indices: Lista de índices de frame a ler (pode ter repetições).
        as_rgb:        Se True, converte BGR → RGB (usar True para RGB, False para NIR).

    Returns:
        Array numpy de forma (T, H, W, C), dtype uint8.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Não foi possível abrir o vídeo: {video_path}")

    # Lê cada índice único uma vez e armazena em cache
    unique_indices = sorted(set(frame_indices))
    cache: dict[int, np.ndarray] = {}

    for idx in unique_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ret, frame = cap.read()
        if ret and frame is not None:
            if as_rgb:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cache[idx] = frame

    cap.release()

    # Dimensões de fallback
    if cache:
        h, w, c = next(iter(cache.values())).shape
    else:
        h, w, c = 112, 112, 3

    # Monta a sequência na ordem dos índices originais (com repetições)
    result: list[np.ndarray] = []
    last_valid: np.ndarray | None = None
    for idx in frame_indices:
        if idx in cache:
            last_valid = cache[idx]
            result.append(cache[idx])
        elif last_valid is not None:
            result.append(last_valid)
        else:
            result.append(np.zeros((h, w, c), dtype=np.uint8))

    return np.stack(result, axis=0)  # (T, H, W, C)


def load_clip(
    video_path: str | Path,
    frame_start: int,
    frame_end: int,
    num_frames: int = 16,
    as_rgb: bool = True,
) -> np.ndarray:
    """
    Carrega um clipe de vídeo com num_frames amostrados uniformemente
    entre frame_start e frame_end.

    Returns:
        Array numpy de forma (T, H, W, C) = (num_frames, H, W, 3), dtype uint8.
    """
    indices = sample_frame_indices(frame_start, frame_end, num_frames)
    return read_frames(video_path, indices, as_rgb=as_rgb)


def get_video_info(video_path: str | Path) -> dict:
    """Retorna metadados básicos de um arquivo de vídeo."""
    cap = cv2.VideoCapture(str(video_path))
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info
